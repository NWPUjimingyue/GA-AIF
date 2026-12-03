"""Values drawn in the decision inset of the framework figure (Fig. 1).

The inset shows one logged decision of GA-AIF with the random probe at kappa = 0.15 on the turbulent masquerade set of
A0: the first frame of the first reshaped spoofing episode of seed 0 at which a navigation probe is selected while the
viewpoint probe is admissible as well. The
script prints the predicted mechanism belief, its entropy, and the information gain and expected free energy of both
probes, which are copied into the TikZ source.

Data: results/rev/r3dec_r_s0.pkl (step 42).
Run from the repository root:  python3 -m figures.fw_values
"""
import pickle
import numpy as np

from figures.style import RES, MECH_SHORT

KAPPA = 0.15


def main():
    R = pickle.load(open(f"{RES}/rev/r3dec_r_s0.pkl", "rb"))
    cls = R["cls"]
    dec = [x for x in R["dec"] if x["best"] == 1 and cls[x["i"]] == 6 and np.isfinite(x["ig_nav"]) and np.isfinite(x["ig_view"])]
    x = sorted(dec, key=lambda d: (d["i"], d["k"]))[0]
    print(f"episode {x['i']}, frame {x['k']} (t = {x['k'] / 10:.1f} s), tau = {R['tau'][x['i']]:.2f} s")
    print("predicted mechanism belief:", {MECH_SHORT[c]: round(float(v), 3) for c, v in enumerate(x["q"])})
    print(f"entropy = {x['H']:.3f} nats, bound = {x['bound']:.3f}")
    for name, ig in (("navigation", x["ig_nav"]), ("viewpoint", x["ig_view"])):
        print(f"{name}: IG = {ig:.3f}, G = {KAPPA - ig:+.3f}")


if __name__ == "__main__":
    main()
