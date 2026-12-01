import csv
f = lambda v: f"{100*float(v):.2f}" if v not in ("", "nan") else "-"
def load(d):
    return {(r["size"], r["detector"], r["mode"]): r for r in csv.DictReader(open(f"{d}/evaluation.csv"))}, list(csv.DictReader(open(f"{d}/proofs.csv")))
old, oldp = load("results/eval-big"); new, newp = load("results/eval-big2")
for det in ("res64_seedmean", "res64_b456_seedmean", "res128", "gated32", "cnn32_seedmean"):
    for mode in ("fixed", "per_size"):
        print(f"\n{det} {mode}")
        for n in ("10", "25", "50"):
            o, w = old[(n, det, mode)], new[(n, det, mode)]
            cell = lambda r, k: f"{f(r[k])}" + (f" [{f(r[k+'_lo'])}-{f(r[k+'_hi'])}]" if k + "_lo" in r else "")
            print(f"  {n:>2}: fa {cell(o,'fa_winnable'):>20} -> {cell(w,'fa_winnable'):>20} | pulled {f(w.get('fa_pulled',''))} walk {f(o['fa_walk'])}->{f(w['fa_walk'])} worst {f(o['fa_worst_level'])}->{f(w['fa_worst_level'])} "
                  f"| catch jl {cell(o,'catch_just_lost')} -> {cell(w,'catch_just_lost')} | rm {cell(o,'catch_rules_miss')} -> {cell(w,'catch_rules_miss')} | unk {f(o['flag_unknown'])}->{f(w['flag_unknown'])} auc {o['auc_median']}->{w['auc_median']} | win med {o['score_winnable_median']}->{w['score_winnable_median']}")
print("\nproofs old -> new")
for o, w in zip(oldp, newp):
    print({k: (o[k], w[k]) for k in o})
