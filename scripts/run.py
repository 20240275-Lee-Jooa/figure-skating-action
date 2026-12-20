from evidence import run as evidence
from control import run as control
from diagnosis import run as check
from core import table
from p1_2 import run as clean
from p2 import run as split
from p3 import run as train
from p4 import run as test
if __name__=='__main__':
    clean();split();train();check();control()
    if any(r['split']=='test' for r in table()):
        test()
        evidence()
