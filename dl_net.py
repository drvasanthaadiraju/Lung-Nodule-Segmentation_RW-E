"""U-Net, Attention U-Net, and a 2D nnU-Net, trained with NumPy.

Windows Application Control blocks the PyTorch DLLs on this machine, so the
layers below carry their own forward and backward passes. The three models
are the published architectures:

U-Net
    Ronneberger encoder-decoder, max-pooling, ReLU, instance norm.
Attention U-Net
    The same U-Net with Oktay attention gates on the skip connections.
nnU-Net
    Isensee 2D plain configuration: strided convolutions, leaky ReLU,
    instance norm, deep supervision, dice plus cross-entropy. This is the
    network and loss, not the full nnU-Net AutoML experiment planner.
"""

from __future__ import annotations

import numpy as np


class Param:
    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)

    def zero_grad(self) -> None:
        self.grad.fill(0.0)


def _im2col(x: np.ndarray, kernel: int, stride: int, pad: int) -> tuple[np.ndarray, int, int]:
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    _, _, height, width = x.shape
    out_h = (height - kernel) // stride + 1
    out_w = (width - kernel) // stride + 1
    shape = (x.shape[0], x.shape[1], out_h, out_w, kernel, kernel)
    strides = (
        x.strides[0],
        x.strides[1],
        stride * x.strides[2],
        stride * x.strides[3],
        x.strides[2],
        x.strides[3],
    )
    view = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    cols = np.ascontiguousarray(view.transpose(0, 2, 3, 1, 4, 5))
    return cols.reshape(x.shape[0] * out_h * out_w, -1), out_h, out_w


def _col2im(
    cols: np.ndarray,
    x_shape: tuple[int, int, int, int],
    kernel: int,
    stride: int,
    pad: int,
    out_h: int,
    out_w: int,
) -> np.ndarray:
    number, channels, height, width = x_shape
    padded_h = height + 2 * pad
    padded_w = width + 2 * pad
    grad = np.zeros((number, channels, padded_h, padded_w), dtype=cols.dtype)
    col = cols.reshape(number, out_h, out_w, channels, kernel, kernel)
    for ky in range(kernel):
        for kx in range(kernel):
            patch = col[:, :, :, :, ky, kx].transpose(0, 3, 1, 2)
            grad[:, :, ky : ky + stride * out_h : stride, kx : kx + stride * out_w : stride] += patch
    if pad:
        return grad[:, :, pad:-pad, pad:-pad]
    return grad


class Conv2d:
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int, pad: int, rng: np.random.Generator):
        fan = in_channels * kernel * kernel
        self.weight = Param(rng.normal(0.0, np.sqrt(2.0 / fan), (out_channels, in_channels, kernel, kernel)))
        self.bias = Param(np.zeros(out_channels, dtype=np.float32))
        self.kernel = kernel
        self.stride = stride
        self.pad = pad

    def params(self) -> list[Param]:
        return [self.weight, self.bias]

    def forward(self, x: np.ndarray) -> np.ndarray:
        cols, out_h, out_w = _im2col(x, self.kernel, self.stride, self.pad)
        weight = self.weight.data.reshape(self.weight.data.shape[0], -1)
        out = cols @ weight.T + self.bias.data
        out = out.reshape(x.shape[0], out_h, out_w, -1).transpose(0, 3, 1, 2)
        self.cache = (x.shape, cols, out_h, out_w)
        return out.astype(np.float32, copy=False)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        x_shape, cols, out_h, out_w = self.cache
        gout = grad.transpose(0, 2, 3, 1).reshape(-1, grad.shape[1])
        self.weight.grad += (gout.T @ cols).reshape(self.weight.data.shape)
        self.bias.grad += gout.sum(axis=0)
        gcols = gout @ self.weight.data.reshape(self.weight.data.shape[0], -1)
        return _col2im(gcols, x_shape, self.kernel, self.stride, self.pad, out_h, out_w)


class InstanceNorm:
    def __init__(self, channels: int):
        self.gamma = Param(np.ones(channels, dtype=np.float32))
        self.beta = Param(np.zeros(channels, dtype=np.float32))
        self.eps = 1e-5

    def params(self) -> list[Param]:
        return [self.gamma, self.beta]

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=(2, 3), keepdims=True)
        var = ((x - mean) ** 2).mean(axis=(2, 3), keepdims=True)
        std = np.sqrt(var + self.eps)
        xhat = (x - mean) / std
        self.cache = (xhat, std)
        gamma = self.gamma.data.reshape(1, -1, 1, 1)
        beta = self.beta.data.reshape(1, -1, 1, 1)
        return gamma * xhat + beta

    def backward(self, grad: np.ndarray) -> np.ndarray:
        xhat, std = self.cache
        gamma = self.gamma.data.reshape(1, -1, 1, 1)
        self.gamma.grad += (grad * xhat).sum(axis=(0, 2, 3))
        self.beta.grad += grad.sum(axis=(0, 2, 3))
        dxhat = grad * gamma
        dxhat_mean = dxhat.mean(axis=(2, 3), keepdims=True)
        dxhat_xhat = (dxhat * xhat).mean(axis=(2, 3), keepdims=True)
        return (dxhat - dxhat_mean - xhat * dxhat_xhat) / std


class ConvBlock:
    def __init__(self, in_channels: int, out_channels: int, stride: int, leak: float, rng: np.random.Generator):
        self.conv = Conv2d(in_channels, out_channels, 3, stride, 1, rng)
        self.norm = InstanceNorm(out_channels)
        self.leak = leak

    def params(self) -> list[Param]:
        return self.conv.params() + self.norm.params()

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.norm.forward(self.conv.forward(x))
        self.pre = h
        if self.leak == 0.0:
            return np.maximum(h, 0.0)
        return np.where(h > 0.0, h, self.leak * h)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.leak == 0.0:
            grad = grad * (self.pre > 0.0)
        else:
            grad = grad * np.where(self.pre > 0.0, 1.0, self.leak)
        return self.conv.backward(self.norm.backward(grad.astype(np.float32, copy=False)))


class MaxPool:
    def forward(self, x: np.ndarray) -> np.ndarray:
        number, channels, height, width = x.shape
        view = x.reshape(number, channels, height // 2, 2, width // 2, 2)
        flat = view.transpose(0, 1, 2, 4, 3, 5).reshape(number, channels, height // 2, width // 2, 4)
        index = np.argmax(flat, axis=-1)
        self.cache = (x.shape, index)
        return flat.max(axis=-1)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        x_shape, index = self.cache
        number, channels, height, width = x_shape
        out = np.zeros((number, channels, height // 2, width // 2, 4), dtype=grad.dtype)
        ar = np.arange(4)
        mask = index[..., None] == ar
        out += grad[..., None] * mask
        out = out.reshape(number, channels, height // 2, width // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5)
        return out.reshape(x_shape)


class Upsample:
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache = x.shape
        return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        number, channels, height, width = self.cache
        view = grad.reshape(number, channels, height, 2, width, 2)
        return view.sum(axis=(3, 5))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def bce_dice_grad(logits: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean of pixel BCE and soft Dice. Returns the loss and d(loss)/d(logits)."""
    prob = _sigmoid(logits)
    count = prob.size
    bce = np.mean(np.maximum(logits, 0.0) - logits * target + np.log1p(np.exp(-np.abs(logits))))
    bce_grad = (prob - target) / count
    inter = float((prob * target).sum())
    denom = float(prob.sum() + target.sum()) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    dprob = -(2.0 * target * denom - (2.0 * inter + 1.0)) / (denom ** 2)
    dice_grad = dprob * prob * (1.0 - prob)
    return float(bce + dice), (bce_grad + dice_grad).astype(np.float32)


class DoubleConv:
    def __init__(self, in_channels: int, out_channels: int, leak: float, rng: np.random.Generator, stride: int = 1):
        self.first = ConvBlock(in_channels, out_channels, stride, leak, rng)
        self.second = ConvBlock(out_channels, out_channels, 1, leak, rng)

    def params(self) -> list[Param]:
        return self.first.params() + self.second.params()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.second.forward(self.first.forward(x))

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return self.first.backward(self.second.backward(grad))


class AttentionGate:
    def __init__(self, skip_channels: int, gate_channels: int, rng: np.random.Generator):
        mid = max(skip_channels // 2, 4)
        self.theta = Conv2d(skip_channels, mid, 1, 1, 0, rng)
        self.phi = Conv2d(gate_channels, mid, 1, 1, 0, rng)
        self.psi = Conv2d(mid, 1, 1, 1, 0, rng)

    def params(self) -> list[Param]:
        return self.theta.params() + self.phi.params() + self.psi.params()

    def forward(self, skip: np.ndarray, gate: np.ndarray) -> np.ndarray:
        added = self.theta.forward(skip) + self.phi.forward(gate)
        activated = np.maximum(added, 0.0)
        alpha = _sigmoid(self.psi.forward(activated))
        self.cache = (skip, alpha, added)
        return skip * alpha

    def backward(self, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        skip, alpha, added = self.cache
        direct = grad * alpha
        dalpha = (grad * skip).sum(axis=1, keepdims=True)
        dactivated = self.psi.backward(dalpha * alpha * (1.0 - alpha))
        dadded = dactivated * (added > 0.0)
        return direct + self.theta.backward(dadded), self.phi.backward(dadded)


def _crop_pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height = min(left.shape[2], right.shape[2])
    width = min(left.shape[3], right.shape[3])

    def crop(value: np.ndarray) -> np.ndarray:
        y0 = (value.shape[2] - height) // 2
        x0 = (value.shape[3] - width) // 2
        return value[:, :, y0 : y0 + height, x0 : x0 + width]

    return crop(left), crop(right)


class UNet:
    """Encoder-decoder. attention=True adds a gate on every skip connection."""

    def __init__(self, base: int, depth: int, attention: bool, rng: np.random.Generator):
        self.attention = attention
        self.channels = [base * (2 ** i) for i in range(depth)]
        channels = self.channels
        self.enc = [DoubleConv(1 if i == 0 else channels[i - 1], channels[i], 0.0, rng) for i in range(depth)]
        self.pools = [MaxPool() for _ in range(depth - 1)]
        self.ups = [Upsample() for _ in range(depth - 1)]
        self.dec = [DoubleConv(channels[i] + channels[i + 1], channels[i], 0.0, rng) for i in range(depth - 2, -1, -1)]
        self.gates = (
            [AttentionGate(channels[i], channels[i + 1], rng) for i in range(depth - 2, -1, -1)] if attention else []
        )
        self.head = Conv2d(channels[0], 1, 1, 1, 0, rng)
        self.head.bias.data.fill(-1.0)

    def params(self) -> list[Param]:
        found: list[Param] = []
        for block in list(self.enc) + list(self.dec) + list(self.gates):
            found.extend(block.params())
        found.extend(self.head.params())
        return found

    def forward(self, x: np.ndarray) -> np.ndarray:
        skips = []
        hidden = x
        for index, block in enumerate(self.enc):
            hidden = block.forward(hidden)
            if index < len(self.enc) - 1:
                skips.append(hidden)
                hidden = self.pools[index].forward(hidden)
        for index, block in enumerate(self.dec):
            hidden = self.ups[index].forward(hidden)
            skip = skips.pop()
            hidden, skip = _crop_pair(hidden, skip)
            if self.attention:
                skip = self.gates[index].forward(skip, hidden)
            hidden = block.forward(np.concatenate([skip, hidden], axis=1))
        return self.head.forward(hidden)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        grad = self.head.backward(grad)
        depth = len(self.enc)
        skip_grad = [None] * (depth - 1)
        for index in range(len(self.dec) - 1, -1, -1):
            grad = self.dec[index].backward(grad)
            enc_index = depth - 2 - index
            skip_c = self.channels[enc_index]
            gskip, gh = grad[:, :skip_c], grad[:, skip_c:]
            if self.attention:
                gskip, ggate = self.gates[index].backward(gskip)
                gh = gh + ggate
            grad = self.ups[index].backward(gh)
            skip_grad[enc_index] = gskip
        grad = self.enc[-1].backward(grad)
        for enc_index in range(depth - 2, -1, -1):
            grad = self.pools[enc_index].backward(grad)
            grad = self.enc[enc_index].backward(skip_grad[enc_index] + grad)
        return grad


class NNUnet:
    """2D nnU-Net plain network with deep supervision."""

    def __init__(self, base: int, depth: int, rng: np.random.Generator):
        self.channels = [base * (2 ** i) for i in range(depth)]
        channels = self.channels
        self.enc = []
        for index, out_c in enumerate(channels):
            in_c = 1 if index == 0 else channels[index - 1]
            stride = 1 if index == 0 else 2
            self.enc.append(DoubleConv(in_c, out_c, 0.01, rng, stride=stride))
        self.ups = [Upsample() for _ in range(depth - 1)]
        self.dec = [
            DoubleConv(channels[i] + channels[i + 1], channels[i], 0.01, rng) for i in range(depth - 2, -1, -1)
        ]
        supervised = min(3, depth)
        # heads[0] is full resolution (channels[0]); later heads are coarser.
        self.heads = [Conv2d(channels[i], 1, 1, 1, 0, rng) for i in range(supervised)]
        for head in self.heads:
            head.bias.data.fill(-1.0)
        self.weights = np.array([1.0, 0.5, 0.25][: len(self.heads)], dtype=np.float32)
        self.weights /= self.weights.sum()

    def params(self) -> list[Param]:
        found: list[Param] = []
        for block in list(self.enc) + list(self.dec):
            found.extend(block.params())
        for head in self.heads:
            found.extend(head.params())
        return found

    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        skips = []
        hidden = x
        for index, block in enumerate(self.enc):
            hidden = block.forward(hidden)
            if index < len(self.enc) - 1:
                skips.append(hidden)
        features = []
        for index, block in enumerate(self.dec):
            hidden = self.ups[index].forward(hidden)
            skip = skips.pop()
            hidden, skip = _crop_pair(hidden, skip)
            hidden = block.forward(np.concatenate([skip, hidden], axis=1))
            features.append(hidden)
        features = features[::-1]
        return [head.forward(feature) for head, feature in zip(self.heads, features)]

    def backward(self, grads: list[np.ndarray]) -> np.ndarray:
        depth = len(self.enc)
        at_decoder = [None] * len(self.dec)
        for head_index, grad in enumerate(grads):
            at_decoder[len(self.dec) - 1 - head_index] = self.heads[head_index].backward(grad)
        skip_grad = [None] * (depth - 1)
        from_up = None
        for index in range(len(self.dec) - 1, -1, -1):
            grad = at_decoder[index]
            if from_up is not None:
                grad = from_up if grad is None else grad + from_up
            grad = self.dec[index].backward(grad)
            enc_index = depth - 2 - index
            skip_c = self.channels[enc_index]
            gskip, gh = grad[:, :skip_c], grad[:, skip_c:]
            from_up = self.ups[index].backward(gh)
            skip_grad[enc_index] = gskip
        grad = self.enc[-1].backward(from_up)
        for enc_index in range(depth - 2, -1, -1):
            grad = self.enc[enc_index].backward(skip_grad[enc_index] + grad)
        return grad


def zero_grad(params: list[Param]) -> None:
    for param in params:
        param.zero_grad()


def adam_step(params: list[Param], moments: list[tuple[np.ndarray, np.ndarray]], lr: float, step: int) -> None:
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    scale = 1.0
    norm = np.sqrt(sum(float(np.sum(param.grad ** 2)) for param in params))
    if norm > 5.0:
        scale = 5.0 / norm
    for param, (moment, velocity) in zip(params, moments):
        grad = param.grad * scale
        if param.data.ndim == 4:
            grad = grad + 1e-4 * param.data
        moment *= beta1
        moment += (1.0 - beta1) * grad
        velocity *= beta2
        velocity += (1.0 - beta2) * (grad * grad)
        mhat = moment / (1.0 - beta1 ** step)
        vhat = velocity / (1.0 - beta2 ** step)
        param.data -= lr * mhat / (np.sqrt(vhat) + eps)


def sgd_step(params: list[Param], velocity: list[np.ndarray], lr: float) -> None:
    mu = 0.99
    norm = np.sqrt(sum(float(np.sum(param.grad ** 2)) for param in params))
    scale = 5.0 / norm if norm > 5.0 else 1.0
    for param, vel in zip(params, velocity):
        grad = param.grad * scale
        if param.data.ndim == 4:
            grad = grad + 3e-5 * param.data
        vel *= mu
        vel += grad
        param.data -= lr * (grad + mu * vel)


def _direction(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    direction = rng.normal(size=shape).astype(np.float32)
    return direction / np.linalg.norm(direction)


def _scalar(output) -> float:
    if isinstance(output, list):
        return float(sum(item.sum() for item in output))
    return float(output.sum())


def check_gradients(seed: int = 0) -> None:
    """Directional derivative check for one weight tensor and the input."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, 1, 32, 32)).astype(np.float32)
    models = {
        "unet": UNet(4, 3, False, rng),
        "attention": UNet(4, 3, True, rng),
        "nnunet": NNUnet(4, 3, rng),
    }
    eps = 1e-2
    for name, model in models.items():
        params = model.params()
        weight = params[0]

        def evaluate(data: np.ndarray, tensor: np.ndarray) -> float:
            saved = weight.data.copy()
            weight.data = tensor
            value = _scalar(model.forward(data))
            weight.data = saved
            return value

        zero_grad(params)
        output = model.forward(x)
        grad_out = [np.ones_like(item) for item in output] if isinstance(output, list) else np.ones_like(output)
        input_grad = model.backward(grad_out)
        w_dir = _direction(weight.data.shape, rng)
        x_dir = _direction(x.shape, rng)
        analytic_w = float(np.sum(weight.grad * w_dir))
        analytic_x = float(np.sum(input_grad * x_dir))
        numeric_w = (evaluate(x, weight.data + eps * w_dir) - evaluate(x, weight.data - eps * w_dir)) / (2 * eps)
        base_plus = _scalar(model.forward(x + eps * x_dir))
        base_minus = _scalar(model.forward(x - eps * x_dir))
        numeric_x = (base_plus - base_minus) / (2 * eps)
        print(
            f"{name:10} weight {analytic_w:.4f} vs {numeric_w:.4f}   "
            f"input {analytic_x:.4f} vs {numeric_x:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    check_gradients()
