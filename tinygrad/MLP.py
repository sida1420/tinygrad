
import random
from Value import Value

class Neuron:
    def __init__(self,nin):
        self.weights=[Value(random.uniform(-1.0,1.0)) for _ in range(nin)]
        self.bias=Value(random.uniform(-1.0,1.0))

    def __call__(self,actin):
        
        #wi * ai + b

        act=sum(wi*ai for wi, ai in zip(self.weights,actin)) + self.bias
        out=act.tanh()
        return out

    def parameters(self):
        return self.weights+[self.bias]


class Layer:
    def __init__(self, nin, nout):
        self.neurons=[Neuron(nin) for _ in range(nout)]

    def __call__(self, actin):

        outs=[n(actin) for n in self.neurons]

        return outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        nlayers=[nin]+nouts

        self.layers=[Layer(nlayers[i-1],nlayers[i]) for i in range(1,len(nlayers))]

    def __call__(self, actin):

        outs=actin

        for layer in self.layers:
            outs=layer(outs)

        return outs
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
