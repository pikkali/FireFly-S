from torch import nn
from timm.models import register_model
from braincog.base.node.node import LIFNode, BaseNode, MultiLIFNode
from braincog.model_zoo.base_module import BaseModule, BaseConvModule
from braincog.datasets import is_dvs_data
from einops import rearrange

@register_model
class SNN7(BaseModule):

    def __init__(self,
                 num_classes=10,
                 step=8,
                 node_type=MultiLIFNode,
                 encode_type='direct',
                 *args,
                 **kwargs):
        super().__init__(step, encode_type, *args, **kwargs)

        self.num_classes = num_classes

        self.node = node_type

        self.dataset = kwargs['dataset']
        assert not is_dvs_data(
            self.dataset), 'SNN7_tiny only support static datasets now'

        self.feature = nn.Sequential(
            BaseConvModule(3, 16, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            BaseConvModule(16, 64, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            nn.MaxPool2d(2),
            BaseConvModule(64, 128, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            BaseConvModule(128, 128, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            nn.MaxPool2d(2),
            BaseConvModule(128, 256, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            BaseConvModule(256, 256, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
            nn.MaxPool2d(2),
            BaseConvModule(256, 512, kernel_size=(3, 3), padding=(1, 1), node=self.node, step=step, **kwargs),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, self.num_classes),
        )

    def forward(self, inputs):
        inputs = self.encoder(inputs)
        self.reset()

        if self.layer_by_layer:
            x = self.feature(inputs)
            x = self.fc(x)
            x = rearrange(x, '(t b) c -> t b c', t=self.step).mean(0)
            return x

        else:
            outputs = []
            for t in range(self.step):
                x = inputs[t]
                x = self.feature(x)
                x = self.fc(x)
                outputs.append(x)

            return sum(outputs) / len(outputs)
