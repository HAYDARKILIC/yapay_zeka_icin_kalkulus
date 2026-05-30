"""autograd_mini — sıfırdan minimal otomatik türev.

Yapay Zekâ için Kalkülüs masterclass'ının 3-4. haftalarında inşa edildi:
    - Dual  : dual sayılarla ileri-mod otomatik türev (a + b*eps, eps**2 = 0)
    - Value : skaler bir çizge üzerinde ters-mod otomatik türev (geri yayılım)

Her ikisi de kasıtlı olarak küçük ve bağımlılığı azdır (yalnızca NumPy); böylece
kaynak kod matematiğin kendisi gibi okunur. PyTorch/JAX ile yarışmak için değil,
o kütüphanelerin ne yaptığını şeffaflaştırmak için vardır.
"""
from .dual import Dual, sin, cos, exp, log, tanh, sqrt
from .value import Value

__all__ = ["Dual", "Value", "sin", "cos", "exp", "log", "tanh", "sqrt"]
__version__ = "0.1.0"
