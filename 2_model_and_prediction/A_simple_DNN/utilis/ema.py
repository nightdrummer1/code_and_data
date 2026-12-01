import numpy as np


def EMA(x:list[float],alpha:float|str = 0.5) ->list[float]:
    ema_lst = []
    x_t = 0


    for i in range(len(x)):
        x_t = alpha*x_t+(1-alpha)*x[i]

        x_t_ = x_t/(1-alpha**(i+1))
        ema_lst.append(x_t_)

    return ema_lst
