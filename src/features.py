# src/features.py
import math

def calculate_angle(x1, y1, x2, y2, x3, y3):
    """计算由三个点构成的夹角"""
    #这个1e-6是什么东西
    a = math.dist([x1, y1], [x2, y2]) + 1e-6
    b = math.dist([x2, y2], [x3, y3]) + 1e-6
    c = math.dist([x1, y1], [x3, y3]) + 1e-6
    #没看懂底下这两步干嘛的。
    cos_angle = (a**2 + b**2 - c**2) / (2 * a * b)
    cos_angle = max(min(cos_angle, 1.0), -1.0)
    #但是我猜这步应该是产出我之前说的窗口内夹角的最大值
    return math.degrees(math.acos(cos_angle))

def calculate_distance(x1, y1, x2, y2):
    """计算两点之间的距离"""
    #我的法克这么简洁的歌老师你在让我不许用库手搓函数的时候从未对我唱过。
    return math.dist([x1, y1], [x2, y2])