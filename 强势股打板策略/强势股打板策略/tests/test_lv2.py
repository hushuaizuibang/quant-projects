from factors.lv2_features import prove_fill

Q0 = dict(time=[], ask=[], ask_vol=[])


def tr(*rows):
    return dict(zip(("time", "price", "volume", "sell_cancel"), map(list, zip(*rows)))) if rows else dict(time=[], price=[], volume=[], sell_cancel=[])


def test_prove_fill():
    f = lambda t, ask=5000, q=Q0: prove_fill(10.0, 1000, 0, ask, 1000, t, q)
    assert f(tr()) == "filled"                                                    # 卖一一直够
    assert f(tr((500, 10.0, 4500, False))) == "missed"                             # 下单前被抢走，后面也没有卖盘
    assert f(tr((500, 10.0, 4500, False), (3000, 9.99, 1000, False))) == "filled"    # 之后有更低价成交够量
    assert f(tr((500, 10.0, 4500, False), (3000, 10.0, 900, False))) == "unknown"    # 同价成交，分不清轮没轮到
    assert f(tr((500, 10.0, 4500, False), (60_000, 9.99, 9000, False))) == "missed"  # 超过 15 秒已经撤单
    assert f(tr((500, 10.0, 4500, True))) == "missed"                              # 卖方撤单也算没了
