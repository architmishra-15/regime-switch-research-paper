"""Reproduce the deterministic checks and training-calibrated illustrations."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import logm, eigvals
from basket_cash_hjb import solve


def main(model_file, output):
    records = []
    rate = .04
    def case(name, mu, var, Q, gamma, buy, sell, n, gain=None):
        beta, bands, residual, steps = solve(mu,var,Q,rate,gamma,buy,sell,n)
        targets = np.clip((np.array(mu)-rate)/(gamma*np.array(var)), 0, 1)
        growth = rate + targets*(np.array(mu)-rate) - gamma*np.array(var)*targets**2/2
        # Perron eigenvalue of the frictionless CRRA moment evolution.
        theta = 1-gamma
        benchmark = max(eigvals(np.asarray(Q)+np.diag(theta*growth)).real)/theta
        assert beta <= benchmark + 1e-9
        for i, (low, high) in enumerate(bands):
            records.append(dict(case=name, state=i, intervals=n, gamma=gamma,
                                mu=mu[i], variance=var[i], buy=buy, sell=sell, gain=gain,
                                low=low, high=high, center=(low+high)/2, width=(high-low)/2,
                                beta=beta, frictionless=benchmark, residual=residual, iterations=steps))
        return beta, bands

    one = ([.08],[.04],[[0]],2)
    for cost in (.008,.004,.002,.001,.000125,.000015625,.000001953125):
        for n in (4000,16000):
            _, bands = case("single",*one,cost,cost,n)
            leading = (3*cost*.5**4/4)**(1/3)
            records[-1]["leading_width"] = leading
            records[-1]["relative_width_error"] = records[-1]["width"]/leading-1
            assert abs(records[-1]["width"]-leading) < .025*leading + 1/n
        if cost >= .001:
            for fraction in (.2,1.8):
                case("fixed_total",*one,fraction*cost,(2-fraction)*cost,16000)
    beta, bands = case("identical_states",[.08,.08],[.04,.04],[[-1,1],[4,-4]],2,.001,.001,4000)
    ref = next(row for row in records if row["case"]=="single" and row["buy"]==.001 and row["intervals"]==4000)
    np.testing.assert_allclose(bands, np.tile([ref["low"],ref["high"]],(2,1)),atol=1/4000)
    assert abs(beta-ref["beta"]) < 1e-9
    j = json.loads(model_file.read_text())
    cov = np.array(j["daily_covariances"])
    mu = 252*(np.array(j["means"])+.5*cov.diagonal(axis1=1,axis2=2)).mean(axis=1)
    var = 252*cov.mean(axis=(1,2))
    Q = np.real_if_close(252*logm(j["transition"]))
    if np.iscomplexobj(Q):
        raise ValueError("Transition matrix lacks a real principal logarithm.")
    for n in (1000,2000):
        case("training_basket",mu,var,Q,5,.001,.001,n)
    for gain in (.01,.025,.05,.075,.1):
        for tax in (.125,.2):
            case("tax_proxy_"+str(tax),mu,var,Q,5,.001,.001+tax*gain,1000,gain)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(key for row in records for key in row)))
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified and saved {len(records)} rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    folder = Path(__file__).resolve().parent
    parser.add_argument("--model", type=Path, default=folder/"training_model.json")
    parser.add_argument("--output", type=Path, default=folder/"basket_cash_results.csv")
    args = parser.parse_args()
    main(args.model, args.output)
