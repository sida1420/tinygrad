



from collections import deque
import math


class Value:
    def __init__(self,data=0.0, children=(), oper=''):
        self._data=data
        self._pre=children
        self._oper=oper
        self._grad=0.0
        self._backward=lambda: None


    #Operations
    def __add__(self, other):
        other = other if isinstance(other,Value) else Value(other)
        ans= Value(self._data+other._data,(self,other),oper='+')

        def _backward():
            self._grad+=ans._grad* 1.0
            other._grad+=ans._grad* 1.0
        
        ans._backward=_backward
        return ans
    def __radd__(self, other):
        return self + other


    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        ans= Value(self._data*other._data,(self,other),oper='*')

        def _backward():
            self._grad+=ans._grad* other._data
            other._grad+=ans._grad* self._data
        
        ans._backward=_backward
        return ans

    def __rmul__(self,other):
        
        return self*other

    def exp(self):
        
        ans=Value(math.exp(self._data),(self,),oper='exp')
        def _backward():
            self._grad+=ans._grad*math.exp(self._data)
        
        ans._backward=_backward
        return ans

    def __truediv__(self, other):
        return self*(other**-1)

    def __rtruediv__(self, other):
        return self/other

    def __pow__(self,other):
        assert isinstance(other,(float,int))
        ans=Value(self._data**other,(self,),oper=f'**{other}')

        def _backward():
            self._grad+=ans._grad*self._data**(other-1)*other

        ans._backward=_backward
        return ans
        
    def __sub__(self,other):
        return self+(-other)
    def __neg__(self):
        return self*-1


    def tanh(self):
        e=(self*2).exp()
        return (e-1)/(e+1)
        

    
    #Presentations
    def __repr__(self):
        return f"Value({self._data})"

    def __str__(self):
        return f"Value({self._data})"

    def visual(self):
        if(self._pre):
            ans=f"{self._data} [{self._pre[0].visual()} {self._oper}"
            for i in range(1, len(self._pre)):
                ans+= f"{self._pre[i].visual()}"
            return ans+"]"
        return f"{self._data}"

    #Backpropagation
    def backward(self):
        
        dep={}
        queue=deque()
        
        def countDep(node):
            if node not in dep:
                dep[node]=0

            for preNode in node._pre:

                dep[preNode] = dep.get(preNode, 0) + 1
                countDep(preNode)

        countDep(self)
        for node in dep:
            node._grad = 0.0
        queue.append(self)
        self._grad=1.0

        while queue:
            node=queue.popleft()
            node._backward()
            for preNode in node._pre:
                dep[preNode]-=1
                if dep[preNode]==0:
                    queue.append(preNode)


