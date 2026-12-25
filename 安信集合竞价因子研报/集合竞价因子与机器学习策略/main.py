"""Run from the project directory. No file output unless --out is supplied."""
import argparse
from pathlib import Path
import pandas as pd
from data.sample import sample
from data.load import read_inputs, validate
from factors.auction import daily_ic
from model.train import fit_scores, event_scores
from backtest.engine import replay
from reporting import tables, event_table
from config import FEATURES


def run(inputs, start, end, cutoff):
    daily, ticks, events = inputs
    validate(*inputs)
    daily = daily.assign(target=daily.close/daily.open-1)
    train = daily[daily.date < cutoff]
    test = daily[(daily.date >= start) & (daily.date < end)].copy()
    if cutoff > start or train.empty or test.empty:
        raise ValueError("Check training and test dates")
    scores = fit_scores(train, test)
    test = test.assign(**scores)
    ic = pd.DataFrame({key: daily_ic(test, key) for key in FEATURES + list(scores)})
    returns, orders = replay(test, ticks, scores)
    summary, monthly = tables(returns)
    result = dict(summary=summary, monthly=monthly, daily=returns, ranker_orders=orders,
                  rank_ic=ic.reset_index())
    if events is not None:
        result["events"] = event_table(event_scores(events, start, end, cutoff))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="directory of prepared CSVs")
    parser.add_argument("--out", type=Path, help="new directory for CSV results")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--train-before", type=pd.Timestamp)
    args = parser.parse_args()
    start = pd.Timestamp(args.year, 1, 1)
    print("LOCAL INPUT" if args.input else "SYNTHETIC DEMO / 合成数据")
    results = run(read_inputs(args.input) if args.input else sample(), start,
                  pd.Timestamp(args.year+1, 1, 1), args.train_before or start)
    print(results["summary"].to_string(index=False))
    if "events" in results:
        print(results["events"].to_string(index=False))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for key, frame in results.items():
            frame.to_csv(args.out / (key + ".csv"), index=False, float_format="%.9g")
