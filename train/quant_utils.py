import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.nn.parameter import Parameter
from torch.autograd import Function
from braincog.model_zoo.base_module import BaseConvModule
from braincog.base.node import MultiLIFNode, LIFNode, BaseNode
from braincog.base.strategy.surrogate import QGateGrad

class ObserverBase(nn.Module):
    def __init__(self, q_level):
        super(ObserverBase, self).__init__()
        self.q_level = q_level

    def update_range(self, min_val, max_val):
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, input):
        if self.q_level == "L":
            min_val = torch.min(input)
            max_val = torch.max(input)
        elif self.q_level == "C":
            input = torch.flatten(input, start_dim=1)
            min_val = torch.min(input, 1)[0]
            max_val = torch.max(input, 1)[0]
        elif self.q_level == "FC":
            min_val = torch.min(input, 1, keepdim=True)[0]
            max_val = torch.max(input, 1, keepdim=True)[0]
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")

        self.update_range(min_val, max_val)

class MinMaxObserver(ObserverBase):
    def __init__(self, q_level, out_channels):
        super(MinMaxObserver, self).__init__(q_level)
        self.num_flag = 0
        self.out_channels = out_channels
        if self.q_level == "L":
            self.register_buffer("min_val", torch.zeros((1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((1), dtype=torch.float32))
        elif self.q_level == "C":
            self.register_buffer("min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
        elif self.q_level == "FC":
            self.register_buffer("min_val", torch.zeros((out_channels, 1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((out_channels, 1), dtype=torch.float32))
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")

    def update_range(self, min_val_cur, max_val_cur):
        if self.q_level == "C":
            min_val_cur.resize_(self.min_val.shape)
            max_val_cur.resize_(self.max_val.shape)
        if self.num_flag == 0:
            self.num_flag += 1
            min_val = min_val_cur
            max_val = max_val_cur
        else:
            min_val = torch.min(min_val_cur, self.min_val)
            max_val = torch.max(max_val_cur, self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)

class MovingAverageMinMaxObserver(ObserverBase):
    def __init__(self, q_level, out_channels, momentum=0.1):
        super(MovingAverageMinMaxObserver, self).__init__(q_level)
        self.momentum = momentum
        self.num_flag = 0
        self.out_channels = out_channels
        if self.q_level == "L":
            self.register_buffer("min_val", torch.zeros((1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((1), dtype=torch.float32))
        elif self.q_level == "C":
            self.register_buffer("min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
        elif self.q_level == "FC":
            self.register_buffer("min_val", torch.zeros((out_channels, 1), dtype=torch.float32))
            self.register_buffer("max_val", torch.zeros((out_channels, 1), dtype=torch.float32))
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")

    def update_range(self, min_val_cur, max_val_cur):
        if self.q_level == "C":
            min_val_cur.resize_(self.min_val.shape)
            max_val_cur.resize_(self.max_val.shape)
        if self.num_flag == 0:
            self.num_flag += 1
            min_val = min_val_cur
            max_val = max_val_cur
        else:
            min_val = self.min_val + self.momentum * (min_val_cur - self.min_val)
            max_val = self.max_val + self.momentum * (max_val_cur - self.max_val)
        self.min_val.copy_(min_val)
        self.max_val.copy_(max_val)

class HistogramObserver(nn.Module):
    def __init__(self, q_level, momentum=0.1, percentile=0.9999):
        super(HistogramObserver, self).__init__()
        self.q_level = q_level
        self.momentum = momentum
        self.percentile = percentile
        self.num_flag = 0
        self.register_buffer("min_val", torch.zeros((1), dtype=torch.float32))
        self.register_buffer("max_val", torch.zeros((1), dtype=torch.float32))

    @torch.no_grad()
    def forward(self, input):
        # MovingAveragePercentileCalibrator
        # PercentileCalibrator
        max_val_cur = torch.kthvalue(
            input.abs().view(-1), int(self.percentile * input.view(-1).size(0)), dim=0
        )[0]
        # MovingAverage
        if self.num_flag == 0:
            self.num_flag += 1
            max_val = max_val_cur
        else:
            max_val = (1 - self.momentum) * self.max_val + self.momentum * max_val_cur
        self.max_val.copy_(max_val)

class Round(Function):
    @staticmethod
    def forward(self, input, observer_min_val, observer_max_val, q_type):
        if q_type == "S":
            max_val = torch.max(
                torch.abs(observer_min_val), torch.abs(observer_max_val)
            )
            min_val = -max_val
        elif q_type == "A":
            max_val = observer_max_val
            min_val = observer_min_val
        else:
            raise ValueError("Unsupported quantization type, only support S/A")
        self.save_for_backward(input, min_val, max_val)
        sign = torch.sign(input)
        output = sign * torch.floor(torch.abs(input) + 0.5)
        return output

    @staticmethod
    def backward(self, grad_output):
        input, min_val, max_val = self.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input.gt(max_val)] = 0
        grad_input[input.lt(min_val)] = 0
        return grad_input, None, None, None

class Quantizer(nn.Module):
    def __init__(self, bits, observer, qaft=False):
        super(Quantizer, self).__init__()
        self.bits = bits
        self.observer = observer
        self.qaft = qaft
        self.q_type = "S"
        # scale/zero_point/eps
        if self.observer.q_level == "L":
            self.register_buffer("scale", torch.ones((1), dtype=torch.float32))
            self.register_buffer("zero_point", torch.zeros((1), dtype=torch.float32))
        elif self.observer.q_level == "C":
            self.register_buffer("scale", torch.ones((self.observer.out_channels, 1, 1, 1), dtype=torch.float32))
            self.register_buffer("zero_point", torch.zeros((self.observer.out_channels, 1, 1, 1), dtype=torch.float32))
        elif self.observer.q_level == "FC":
            self.register_buffer("scale", torch.ones((self.observer.out_channels, 1), dtype=torch.float32))
            self.register_buffer("zero_point", torch.zeros((self.observer.out_channels, 1), dtype=torch.float32))
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")
        self.register_buffer("eps", torch.tensor((torch.finfo(torch.float32).eps), dtype=torch.float32))

    def update_qparams(self):
        raise NotImplementedError

    def round(self, input, observer_min_val, observer_max_val, q_type):
        output = Round.apply(input, observer_min_val, observer_max_val, q_type)
        return output

    def forward(self, input):
        if self.bits == 32:
            output = input
        elif self.bits == 1:
            print("！Binary quantization is not supported ！")
            assert self.bits != 1
        else:
            if not self.qaft:
                # qat, update quant_para
                if self.training:
                    self.observer(input)  # update observer_min and observer_max
                    self.update_qparams()  # update scale and zero_point
            output = (
                torch.clamp(
                    self.round(
                        input / self.scale.clone() - self.zero_point,
                        self.observer.min_val / self.scale - self.zero_point,
                        self.observer.max_val / self.scale - self.zero_point,
                        self.q_type
                    ),
                    self.quant_min_val,
                    self.quant_max_val
                )
                + self.zero_point
            ) * self.scale.clone()
        return output

    @torch.no_grad()
    def quant(self, input):
        if self.bits == 32:
            output = input
        elif self.bits == 1:
            print("！Binary quantization is not supported ！")
            assert self.bits != 1
        else:
            output = torch.clamp(
                self.round(
                    input / self.scale.clone() - self.zero_point,
                    self.observer.min_val / self.scale - self.zero_point,
                    self.observer.max_val / self.scale - self.zero_point,
                    self.q_type
                ),
                self.quant_min_val,
                self.quant_max_val
            )
        return output

class SignedQuantizer(Quantizer):
    def __init__(self, *args, **kwargs):
        super(SignedQuantizer, self).__init__(*args, **kwargs)
        self.register_buffer("quant_min_val", torch.tensor((-(1 << (self.bits - 1))), dtype=torch.float32))
        self.register_buffer("quant_max_val", torch.tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))

class UnsignedQuantizer(Quantizer):
    def __init__(self, *args, **kwargs):
        super(UnsignedQuantizer, self).__init__(*args, **kwargs)
        self.register_buffer("quant_min_val", torch.tensor((0), dtype=torch.float32))
        self.register_buffer("quant_max_val", torch.tensor(((1 << self.bits) - 1), dtype=torch.float32))

class SymmetricQuantizer(SignedQuantizer):
    def update_qparams(self):
        self.q_type = "S"
        quant_range = (float(self.quant_max_val - self.quant_min_val) / 2)  # quantized_range
        float_range = torch.max(torch.abs(self.observer.min_val), torch.abs(self.observer.max_val))  # float_range
        scale = float_range / quant_range  # scale
        scale = torch.max(scale, self.eps)  # processing for very small scale
        zero_point = torch.zeros_like(scale)  # zero_point
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)

class AsymmetricQuantizer(UnsignedQuantizer):
    def update_qparams(self):
        self.q_type = "A"
        quant_range = float(self.quant_max_val - self.quant_min_val)  # quantized_range
        float_range = self.observer.max_val - self.observer.min_val  # float_range
        scale = float_range / quant_range  # scale
        scale = torch.max(scale, self.eps)  # processing for very small scale
        sign = torch.sign(self.observer.min_val)
        zero_point = sign * torch.floor(torch.abs(self.observer.min_val / scale) + 0.5)  # zero_point
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)

class LsqQuantizer(nn.Module):
    def __init__(self, q_bits, q_type="S", q_level="C", quant_inference=False):
        super().__init__()

        self.q_bits = q_bits
        self.q_type = q_type
        self.q_level = q_level
        self.quant_inference = quant_inference
        self.scale = nn.Parameter(torch.ones(1))

        if q_type == "S":
            # signed weight is quantized to [-2^(b-1), 2^(b-1) - 1]
            self.w_thd_neg = -(1 << (q_bits - 1))
            self.w_thd_pos = (1 << (q_bits - 1)) - 1
            self.b_thd_neg = -(1 << (q_bits * 2 - 1))
            self.b_thd_pos = (1 << (q_bits * 2 - 1)) - 1
        elif q_type == "A":
            # unsigned weight is quantized to [0, 2^b - 1]
            self.w_thd_neg = 0
            self.w_thd_pos = (1 << q_bits) - 1
            self.b_thd_neg = 0
            self.b_thd_pos = (1 << (q_bits * 2)) - 1
        else:
            raise ValueError("Unsupported symmetric type, only support S/A")

    def init_from(self, x):
        if self.q_level in ["C", "FC"]:
            dim = list(range(1, x.dim()))
            mean_value = x.detach().abs().mean(dim=dim, keepdim=True)
        elif self.q_level == "L":
            mean_value = x.detach().abs().mean()
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")

        # Adjust scale initialization
        self.scale.data = mean_value * 2 / (self.w_thd_pos ** 0.5)

    def grad_scale(self, x, scale):
        return (x - x * scale).detach() + x * scale

    def forward(self, x, data_type='W'):
        if data_type == 'B' or data_type == 'T':
            x = reshape_to_weight(x) if self.q_level == 'C' else reshape_to_fc_weight(x)

        s_grad_scale = 1.0
        s_scale = torch.abs(self.grad_scale(self.scale, s_grad_scale))

        x = x / s_scale
        x = (x.round() - x).detach() + x
        if data_type == 'W':
            x = torch.clamp(x, self.w_thd_neg, self.w_thd_pos)
        elif data_type == 'B' or data_type == 'T':
            x = torch.clamp(x, self.b_thd_neg, self.b_thd_pos)
        else:
            raise ValueError("Unsupported data type, only support W/B/T")
        if not self.quant_inference:
            x = x * s_scale
        if data_type == 'B' or data_type == 'T':
            x = reshape_to_bias(x)
        return x

class DsqQuantizer(nn.Module):
    def __init__(self, q_bits, q_type="S", q_level="C", alpha=0.4, quant_inference=False):
        super().__init__()

        self.q_bits = q_bits
        self.q_type = q_type
        self.q_level = q_level
        self.alpha = alpha
        self.quant_inference = quant_inference

        self.scale = nn.Parameter(torch.ones(1))

        if q_type == "S":
            # signed weight is quantized to [-2^(b-1), 2^(b-1) - 1]
            self.w_thd_neg = -(1 << (q_bits - 1))
            self.w_thd_pos = (1 << (q_bits - 1)) - 1
            self.b_thd_neg = -(1 << (q_bits * 2 - 1))
            self.b_thd_pos = (1 << (q_bits * 2 - 1)) - 1
        elif q_type == "A":
            # unsigned weight is quantized to [0, 2^b - 1]
            self.w_thd_neg = 0
            self.w_thd_pos = (1 << q_bits) - 1
            self.b_thd_neg = 0
            self.b_thd_pos = (1 << (q_bits * 2)) - 1
        else:
            raise ValueError("Unsupported symmetric type, only support S/A")

        self.tanh_scale = 1 / (1 - alpha)
        self.tanh_k = math.log((self.tanh_scale + 1) / (self.tanh_scale - 1))

    def init_from(self, x):
        if self.q_level in ["C", "FC"]:
            dim = list(range(1, x.dim()))
            mean_value = x.detach().abs().mean(dim=dim, keepdim=True)
        elif self.q_level == "L":
            mean_value = x.detach().abs().mean()
        else:
            raise ValueError("Unsupported quantization level, only support L/C/FC")

        # Adjust scale initialization
        self.scale.data = mean_value * 2 / (self.w_thd_pos ** 0.5)

    def forward(self, x, data_type='W'):
        if data_type == 'B' or data_type == 'T':
            x = reshape_to_weight(x) if self.q_level == 'C' else reshape_to_fc_weight(x)
        scale = torch.abs(self.scale)
        x = x / scale
        if data_type == 'W':
            x = torch.clamp(x, self.w_thd_neg, self.w_thd_pos)
        elif data_type == 'B' or data_type == 'T':
            x = torch.clamp(x, self.b_thd_neg, self.b_thd_pos)
        else:
            raise ValueError("Unsupported data type, only support W/B/T")
        x = x.floor() + (self.tanh_scale * torch.tanh(self.tanh_k * (x - x.floor() - 0.5))) * 0.5 + 0.5
        x = (x.round() - x).detach() + x
        if not self.quant_inference:
            x = x * scale
        if data_type == 'B' or data_type == 'T':
            x = reshape_to_bias(x)
        return x

class QuantMultiLIFNode(BaseNode):
    def __init__(self, quantizer, out_channels=1, threshold=0.5, tau=2., act_fun=QGateGrad, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tau = tau
        self.quantizer = quantizer
        if isinstance(act_fun, str):
            act_fun = eval(act_fun)
        self.act_fun = act_fun(alpha=2., requires_grad=False)
        self.threshold = Parameter(torch.as_tensor(threshold).repeat(out_channels), requires_grad=self.requires_thres_grad)
        self.fire_rate = torch.as_tensor(self.fire_rate).repeat(out_channels)

    def integral(self, inputs):
        self.mem = self.mem + (inputs - self.mem) / self.tau

    def calc_spike(self):
        threshold = self.quantizer(self.get_thres(), data_type='T')
        self.spike = self.act_fun(self.mem - threshold.view(1, -1, 1, 1))
        detach_spike = self.spike.detach()
        self.mem = self.mem * (1 - detach_spike)
        if self.stat_fire_rate:
            cur_fire_rate = detach_spike.sum(dim=(0, 2, 3)) * detach_spike.size(1) / detach_spike.numel()
            if self.first_input:
                self.first_input = False
                self.fire_rate = cur_fire_rate
            else:
                self.fire_rate = 0.99 * self.fire_rate + 0.01 * cur_fire_rate

class QuantConv2d(nn.Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
        q_bits=8,
        q_type="S",
        q_level="C",
        observer="LSQ",
        quant_inference=False,
        qaft=False
    ):
        super(QuantConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
        )
        self.observer = observer
        self.quant_inference = quant_inference
        # SymmetricQuantizer
        if q_type == "S":
            if observer == "MinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        # AsymmetricQuantizer
        elif q_type == "A":
            if observer == "MinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        else:
            raise ValueError("Unsupported quantization type, only support S/A")

    def forward(self, input):
        if self.observer == "LSQ" or self.observer == "DSQ":
            quant_weight = self.quantizer(self.weight, data_type='W')
            quant_bias = self.quantizer(self.bias, data_type='B')
        else:
            raise NotImplementedError
        output = F.conv2d(
            input,
            quant_weight,
            quant_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        return output

def reshape_to_activation(input):
    return input.reshape(1, -1, 1, 1)

def reshape_to_weight(input):
    return input.reshape(-1, 1, 1, 1)

def reshape_to_fc_weight(input):
    return input.reshape(-1, 1)

def reshape_to_bias(input):
    return input.reshape(-1)

class QuantBNFuseConv2d(QuantConv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=False,
        padding_mode="zeros",
        eps=1e-5,
        momentum=0.1,
        q_bits=8,
        q_type="S",
        q_level="C",
        observer="LSQ",
        pretrained=False,
        quant_inference=False,
        qaft=False,
        bn_fuse_calib=True,
    ):
        super(QuantBNFuseConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
        )
        self.num_flag = 0
        self.observer = observer
        self.pretrained = pretrained
        self.quant_inference = quant_inference
        self.qaft = qaft
        self.bn_fuse_calib = bn_fuse_calib
        self.eps = eps
        self.momentum = momentum
        self.gamma = nn.Parameter(torch.Tensor(out_channels))
        self.beta = nn.Parameter(torch.Tensor(out_channels))
        self.register_buffer("running_mean", torch.zeros((out_channels), dtype=torch.float32))
        self.register_buffer("running_var", torch.ones((out_channels), dtype=torch.float32))
        init.uniform_(self.gamma)
        init.zeros_(self.beta)
        # SymmetricQuantizer
        if q_type == "S":
            if observer == "MinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        # AsymmetricQuantizer
        elif q_type == "A":
            if observer == "MinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_channels if q_level == "C" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        else:
            raise ValueError("Unsupported quantization type, only support S/A")

    def forward(self, input):
        if not self.qaft:
            # qat, calibrate bn_statis_para
            if self.training:
                output = F.conv2d(
                    input,
                    self.weight,
                    self.bias,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                )
                dims = [dim for dim in range(4) if dim != 1]
                batch_mean = torch.mean(output, dim=dims)
                batch_var = torch.var(output, dim=dims)
                with torch.no_grad():
                    if self.num_flag == 0 and not self.pretrained:
                        self.num_flag += 1
                        self.running_mean.copy_(batch_mean)
                        self.running_var.copy_(batch_var)
                    else:
                        self.running_mean += self.momentum * (batch_mean - self.running_mean)
                        self.running_var += self.momentum * (batch_var - self.running_var)

                bias = 0 if self.bias is None else self.bias
                bias_fused = reshape_to_bias(
                    self.beta + (bias - batch_mean) * (self.gamma / torch.sqrt(batch_var + self.eps))
                )
                var = self.running_var if self.bn_fuse_calib else batch_var
                weight_fused = self.weight * reshape_to_weight(
                    self.gamma / torch.sqrt(var + self.eps)
                )
            else:
                bias = 0 if self.bias is None else self.bias
                bias_fused = reshape_to_bias(
                    self.beta + (bias - self.running_mean) * (self.gamma / torch.sqrt(self.running_var + self.eps))
                )
                weight_fused = self.weight * reshape_to_weight(
                    self.gamma / torch.sqrt(self.running_var + self.eps)
                )
        else:
            # qaft, freeze bn_statis_para
            bias = 0 if self.bias is None else self.bias
            bias_fused = reshape_to_bias(
                self.beta + (bias - self.running_mean) * (self.gamma / torch.sqrt(self.running_var + self.eps))
            )
            weight_fused = self.weight * reshape_to_weight(
                self.gamma / torch.sqrt(self.running_var + self.eps)
            )

        if self.observer == "LSQ" or self.observer == "DSQ":
            weight_fused = self.quantizer(weight_fused, data_type='W')
            bias_fused = self.quantizer(bias_fused, data_type='B')
        else:
            raise NotImplementedError

        if not self.qaft:
            # qat, quant_bn_fuse_conv
            if self.training:
                if not self.bn_fuse_calib:
                    output = F.conv2d(
                        input,
                        weight_fused,
                        bias_fused,
                        self.stride,
                        self.padding,
                        self.dilation,
                        self.groups,
                    )
                else:
                    output = F.conv2d(
                        input,
                        weight_fused,
                        None,
                        self.stride,
                        self.padding,
                        self.dilation,
                        self.groups
                    )
                    output *= reshape_to_activation(
                        torch.sqrt(self.running_var + self.eps)
                        / torch.sqrt(batch_var + self.eps)
                    )
                    output += reshape_to_activation(bias_fused)
            else:
                if self.quant_inference:
                    output = F.conv2d(
                        input,
                        weight_fused,
                        bias_fused,
                        self.stride,
                        self.padding,
                        self.dilation,
                        self.groups
                    )
                    # output *= 1.0
                    # output += reshape_to_activation(bias_fused)
                else:
                    output = F.conv2d(
                        input,
                        weight_fused,
                        bias_fused,
                        self.stride,
                        self.padding,
                        self.dilation,
                        self.groups
                    )
        else:
            # qaft, quant_bn_fuse_conv
            output = F.conv2d(
                input,
                weight_fused,
                bias_fused,
                self.stride,
                self.padding,
                self.dilation,
                self.groups
            )
        return output

class QuantLinear(nn.Linear):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        q_bits=8,
        q_type="S",
        q_level="C",
        observer="LSQ",
        quant_inference=False,
        qaft=False
    ):
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        self.observer = observer
        self.quant_inference = quant_inference
        # SymmetricQuantizer
        if q_type == "S":
            if observer == "MinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_features if q_level == "FC" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = SymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_features if q_level == "FC" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        # AsymmetricQuantizer
        elif q_type == "A":
            if observer == "MinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MinMaxObserver(q_level=q_level, out_channels=out_features if q_level == "FC" else None),
                    qaft=qaft
                )
            elif observer == "MovingAverageMinMax":
                self.quantizer = AsymmetricQuantizer(
                    bits=q_bits,
                    observer=MovingAverageMinMaxObserver(q_level=q_level, out_channels=out_features if q_level == "FC" else None),
                    qaft=qaft
                )
            elif observer == "LSQ":
                self.quantizer = LsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            elif observer == "DSQ":
                self.quantizer = DsqQuantizer(
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    quant_inference=quant_inference
                )
                self.quantizer.init_from(self.weight)
            else:
                raise ValueError("Unsupported observer, only support MinMax/MovingAverageMinMax")
        else:
            raise ValueError("Unsupported quantization type, only support S/A")

    def forward(self, input):
        bias = reshape_to_bias(torch.Tensor(0)) if self.bias is None else self.bias
        if self.observer == "LSQ" or self.observer == "DSQ":
            quant_weight = self.quantizer(self.weight, data_type='W')
            quant_bias = self.quantizer(bias, data_type='B')
        else:
            raise NotImplementedError

        if self.quant_inference:
            print(F.linear(input, quant_weight, quant_bias))
            output = F.linear(input, quant_weight, quant_bias) * torch.abs(self.quantizer.scale).view(1, -1)
        else:
            output = F.linear(input, quant_weight, quant_bias)
        # output = F.linear(input, quant_weight, bias) * torch.tensor([10, 12, 13, 10, 11, 8, 16, 12, 14, 14], device="cuda").view(1, -1)
        return output

class ScaleLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ScaleLinear, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.scale = nn.Parameter(torch.ones(out_features))

    def forward(self, x):
        x = self.linear(x)
        x = x * self.scale.view(1, -1)
        return x

def add_quant_op(
    module,
    q_bits=8,
    q_type="S",
    q_level="C",
    observer="LSQ",
    bn_fuse_calib=True,
    pretrained=False,
    qaft=False
):
    skip_encoder = True
    for name, child in module.named_children():
        if isinstance(child, BaseConvModule):
            if skip_encoder:
                skip_encoder = False
            else:
                quant_bn_fuse_conv = QuantBNFuseConv2d(
                    child.conv.in_channels,
                    child.conv.out_channels,
                    child.conv.kernel_size,
                    stride=child.conv.stride,
                    padding=child.conv.padding,
                    dilation=child.conv.dilation,
                    groups=child.groups,
                    bias=child.conv.bias is not None,
                    padding_mode=child.conv.padding_mode,
                    eps=child.bn.eps,
                    momentum=child.bn.momentum,
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level=q_level,
                    observer=observer,
                    pretrained=pretrained,
                    quant_inference=False,
                    qaft=qaft,
                    bn_fuse_calib=bn_fuse_calib
                )
                if child.conv.bias is not None:
                    quant_bn_fuse_conv.bias.data = child.conv.bias

                quant_bn_fuse_conv.weight.data = child.conv.weight
                quant_bn_fuse_conv.gamma.data = child.bn.weight
                quant_bn_fuse_conv.beta.data = child.bn.bias
                quant_bn_fuse_conv.running_mean.copy_(child.bn.running_mean)
                quant_bn_fuse_conv.running_var.copy_(child.bn.running_var)
                module._modules[name].conv = quant_bn_fuse_conv
                module._modules[name].bn = nn.Identity()
                if isinstance(child.node, MultiLIFNode) or isinstance(child.node, LIFNode):
                    module._modules[name].node = QuantMultiLIFNode(
                        quantizer=quant_bn_fuse_conv.quantizer,
                        out_channels=quant_bn_fuse_conv.out_channels,
                        tau=child.node.tau,
                        step=child.node.step,
                        layer_by_layer=child.node.layer_by_layer,
                        requires_thres_grad=child.node.requires_thres_grad,
                        sigmoid_thres=child.node.sigmoid_thres
                    )
                    threshold = child.node.threshold.data.clone().detach()
                    if isinstance(child.node, LIFNode):
                        threshold = threshold.repeat(quant_bn_fuse_conv.out_channels)
                    module._modules[name].node.threshold.data = threshold
                else:
                    raise NotImplementedError
        elif isinstance(child, nn.Linear):
            if child.bias is not None:
                quant_linear = QuantLinear(
                    child.in_features,
                    child.out_features,
                    bias=True,
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    observer=observer,
                    quant_inference=False,
                    qaft=qaft
                )
                quant_linear.bias.data = child.bias
            else:
                quant_linear = QuantLinear(
                    child.in_features,
                    child.out_features,
                    bias=False,
                    q_bits=q_bits,
                    q_type=q_type,
                    q_level="FC" if q_level == "C" else q_level,
                    observer=observer,
                    quant_inference=False,
                    qaft=qaft
                )
            quant_linear.weight.data = child.weight
            module._modules[name] = quant_linear
        else:
            add_quant_op(
                child,
                q_bits=q_bits,
                q_type=q_type,
                q_level=q_level,
                observer=observer,
                bn_fuse_calib=bn_fuse_calib,
                pretrained=pretrained,
                qaft=qaft
            )

def prepare(
    model,
    inplace=False,
    q_bits=8,
    q_type="S",
    q_level="C",
    observer="LSQ",
    bn_fuse_calib=True,
    pretrained=False,
    qaft=False
):
    if not inplace:
        model = copy.deepcopy(model)
    add_quant_op(
        model,
        q_bits=q_bits,
        q_type=q_type,
        q_level=q_level,
        observer=observer,
        bn_fuse_calib=bn_fuse_calib,
        pretrained=pretrained,
        qaft=qaft
    )
    return model

def convert_op(model, info=None, is_outermost=True):
    if info is None:
        info = {'total_zeros': 0, 'total_params': 0}

    skip_encoder = True
    for name, child in model.named_children():
        if isinstance(child, BaseConvModule):
            if skip_encoder:
                skip_encoder = False
            else:
                child.conv.quant_inference = True
                child.conv.quantizer.quant_inference = True
                if not child.conv.qaft:
                    bias = 0 if child.conv.bias is None else child.conv.bias
                    bias_fused = reshape_to_bias(
                        child.conv.beta + (bias - child.conv.running_mean) * (child.conv.gamma / torch.sqrt(child.conv.running_var + child.conv.eps)))
                    weight_fused = child.conv.weight * reshape_to_weight(
                        child.conv.gamma / torch.sqrt(child.conv.running_var + child.conv.eps))
                else:
                    bias = 0 if child.conv.bias is None else child.conv.bias
                    bias_fused = reshape_to_bias(
                        child.conv.beta + (bias - child.conv.running_mean) * (child.conv.gamma / torch.sqrt(child.conv.running_var + child.conv.eps)))
                    weight_fused = child.conv.weight * reshape_to_weight(
                        child.conv.gamma / torch.sqrt(child.conv.running_var + child.conv.eps))
                quant_weight = child.conv.quantizer(weight_fused, data_type='W')
                quant_bias = child.conv.quantizer(bias_fused, data_type='B')
                quant_thres = child.node.quantizer(child.node.get_thres(), data_type='T')

                zero_params = quant_weight.eq(0).sum().item()
                total_params = quant_weight.numel()
                info['total_zeros'] += zero_params
                info['total_params'] += total_params

                zero_out_channels_indices = torch.where(quant_weight.abs().sum(dim=(1, 2, 3)).eq(0))[0]
                nonzero_out_channels_indices = torch.where(quant_weight.abs().sum(dim=(1, 2, 3)).ne(0))[0]
                selected_bias = quant_bias[zero_out_channels_indices]
                selected_threshold = quant_thres[zero_out_channels_indices]

                mem = torch.zeros_like(selected_bias)
                keep_indices = torch.ones_like(selected_bias, dtype=torch.bool)
                for _ in range(child.node.step):
                    mem = mem + (selected_bias - mem) / child.node.tau
                    over_threshold = mem > selected_threshold
                    mem[over_threshold] = 0
                    keep_indices[over_threshold] = False

                nonzero_out_channels_indices = torch.cat([nonzero_out_channels_indices, zero_out_channels_indices[~keep_indices]])
                zero_out_channels_indices = zero_out_channels_indices[keep_indices]

                out_channels = nonzero_out_channels_indices.numel()
                if 'nonzero_channels' in info:
                    nonzero_in_channels_indices = info['nonzero_channels']
                    in_channels = nonzero_in_channels_indices.numel()
                else:
                    in_channels = child.conv.in_channels
                    nonzero_in_channels_indices = torch.arange(in_channels)
                info['nonzero_channels'] = nonzero_out_channels_indices
                info['out_channels'] = child.conv.out_channels

                child.conv = nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=child.conv.kernel_size,
                    stride=child.conv.stride,
                    padding=child.conv.padding,
                    dilation=child.conv.dilation,
                    groups=child.conv.groups,
                    bias=True,
                    padding_mode=child.conv.padding_mode)

                if isinstance(child.node, QuantMultiLIFNode):
                    child.node = MultiLIFNode(
                        out_channels=out_channels,
                        tau=child.node.tau,
                        step=child.node.step,
                        layer_by_layer=child.node.layer_by_layer,
                        requires_thres_grad=child.node.requires_thres_grad,
                        sigmoid_thres=child.node.sigmoid_thres)
                    if child.node.sigmoid_thres:
                        raise NotImplementedError
                else:
                    raise NotImplementedError

                child.conv.weight.data = quant_weight[nonzero_out_channels_indices[:, None], nonzero_in_channels_indices]
                child.conv.bias.data = quant_bias[nonzero_out_channels_indices]
                child.node.threshold.data = quant_thres[nonzero_out_channels_indices]

                info[f"Conv Layer {name}"] = {
                    'max_bias': child.conv.bias.data.max().item(),
                    'min_bias': child.conv.bias.data.min().item(),
                    'max_weight': child.conv.weight.data.max().item(),
                    'min_weight': child.conv.weight.data.min().item(),
                    'max_threshold': child.node.threshold.data.max().item(),
                    'min_threshold': child.node.threshold.data.min().item(),
                    'zero_params': zero_params,
                    'total_params': total_params,
                    'total_channel': child.conv.weight.data.size(0),
                    'sparsity': float(f"{100 * zero_params / total_params:.2f}")}

        elif isinstance(child, QuantLinear):
            child.quant_inference = True
            child.quantizer.quant_inference = True
            quant_weight = child.quantizer(child.weight, data_type='W')
            quant_bias = child.quantizer(child.bias, data_type='B')
            scale_data = child.quantizer.scale.data.abs()

            zero_params = quant_weight.eq(0).sum().item()
            total_params = quant_weight.numel()
            info['total_zeros'] += zero_params
            info['total_params'] += total_params
            # zero_channels = quant_weight.abs().sum(dim=1).eq(0).sum().item()
            if 'nonzero_channels' in info:
                assert child.in_features % info['out_channels'] == 0
                times = child.in_features // info['out_channels']
                in_features = info['nonzero_channels'].numel() * times
                nonzero_in_features_indices = torch.concatenate([torch.arange(idx * times, (idx + 1) * times) for idx in info['nonzero_channels']])
                del info['nonzero_channels']
                del info['out_channels']
            else:
                in_features = child.in_features
                nonzero_in_features_indices = torch.arange(in_features)
            scale_linear = ScaleLinear(in_features, child.out_features, bias=True)
            scale_linear.linear.weight.data = quant_weight[:, nonzero_in_features_indices]
            scale_linear.linear.bias.data = quant_bias
            scale_linear.scale.data = scale_data.view(-1)
            model._modules[name] = scale_linear
            info[f'FC Layer {name}'] = {
                'max_bias': quant_bias.max().item(),
                'min_bias': quant_bias.min().item(),
                'max_weight': quant_weight.max().item(),
                'min_weight': quant_weight.min().item(),
                'zero_params': zero_params,
                'total_params': total_params,
                'total_channel': quant_weight.size(0),
                'sparsity': float(f"{100 * zero_params / total_params:.2f}")}
        else:
            convert_op(child, info, is_outermost=False)

    if is_outermost and info:
        if 'total_params' in info and info['total_params'] != 0:
            total_sparsity = 100 * info['total_zeros'] / info['total_params']
            info['total_sparsity'] = float(f"{total_sparsity:.2f}")
        if 'nonzero_channels' in info:
            del info['nonzero_channels']
        if 'out_channels' in info:
            del info['out_channels']
    if is_outermost:
        return info

def quant_infer_op(model):
    skip_encoder = True
    for name, child in model.named_children():
        if isinstance(child, BaseConvModule):
            if skip_encoder:
                skip_encoder = False
            else:
                child.conv.quant_inference = True
                child.conv.quantizer.quant_inference = True
        elif isinstance(child, QuantLinear):
            child.quant_inference = True
            child.quantizer.quant_inference = True
        else:
            quant_infer_op(child)

def stat_fire_rate_op(model):
    skip_encoder = False
    for name, child in model.named_children():
        if isinstance(child, BaseConvModule):
            if skip_encoder:
                skip_encoder = False
            else:
                child.node.stat_fire_rate = True
                child.node.first_input = True
        elif isinstance(child, QuantLinear) or isinstance(child, ScaleLinear) or isinstance(child, nn.Linear):
            pass
        else:
            stat_fire_rate_op(child)

def get_fire_rate_op(model, fire_rate=None, is_outermost=True):
    if fire_rate is None:
        fire_rate = {}

    skip_encoder = False
    for name, child in model.named_children():
        if isinstance(child, BaseConvModule):
            if skip_encoder:
                skip_encoder = False
            else:
                fire_rate[f"Conv Layer {name}"] = child.node.fire_rate
        elif isinstance(child, QuantLinear) or isinstance(child, nn.Linear):
            pass
        else:
            get_fire_rate_op(child, fire_rate, is_outermost=False)

    if is_outermost and fire_rate:
        return fire_rate

def convert(model, inplace=False):
    if not inplace:
        model = copy.deepcopy(model)
    info = convert_op(model)
    #     del info['nonzero_channels']
    #     del info['out_channels']
    return info

def quant_infer(model, inplace=False):
    if not inplace:
        model = copy.deepcopy(model)
    quant_infer_op(model)

def stat_fire_rate(model, inplace=False):
    if not inplace:
        model = copy.deepcopy(model)
    stat_fire_rate_op(model)

def get_fire_rate(model):
    fire_rate = get_fire_rate_op(model)
    return fire_rate
