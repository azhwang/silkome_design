"""
Material parameters for the DN-GIC shrinkage-stress model.

EVERY number here is an approximate literature-range value recalled from
memory, not taken from a source opened during this work. Each comes with a
(low, high) range, and the design conclusions in fe_shrinkage.py are drawn
from Monte Carlo sweeps over those ranges, not from the point estimates.
Replace these with sourced, measured values before publishing anything.

Units: moduli in GPa, strains as volumetric percent (1.0 = 1 % vol).

Restorative parameters (per material):
  E        final elastic modulus once cured, dry (GPa)
  E_wet    modulus after 7 days in water (GPa); water plasticizes the matrix
  nu       Poisson's ratio
  S_pg     POST-GEL volumetric shrinkage (% vol). Only shrinkage after the
           gel point builds stress; before it the paste flows and relaxes.
           For acid-base (glass ionomer) setting this is an *effective*
           value that already folds in the slow set and early relaxation.
  H7       hygroscopic volumetric expansion after 7 days in water (% vol)
  m        exponent for how modulus builds with post-gel conversion,
           E(a) = E * a**m with a in [0, 1]
"""

TOOTH = {
    "enamel": {"E": 80.0, "nu": 0.30, "range_E": (70.0, 90.0)},
    "dentin": {"E": 18.0, "nu": 0.31, "range_E": (15.0, 20.0)},
}

# Point estimate + (low, high) range for each uncertain restorative parameter.
RESTORATIVES = {
    "Conventional composite (single 4 mm bulk)": {
        "E": (12.0, 10.0, 15.0), "E_wet": (10.5, 8.5, 13.0), "nu": 0.30,
        "S_pg": (1.5, 1.0, 2.1), "H7": (0.6, 0.3, 1.0), "m": 1.0,
        "bond_MPa": (25.0, 18.0, 35.0),
        "note": "Microhybrid; bonded with etch + adhesive.",
    },
    "Bulk-fill composite (addition-fragmentation type)": {
        "E": (10.0, 8.0, 12.0), "E_wet": (9.0, 7.0, 11.0), "nu": 0.30,
        "S_pg": (0.9, 0.6, 1.3), "H7": (0.5, 0.3, 0.9), "m": 1.0,
        "bond_MPa": (25.0, 18.0, 35.0),
        "note": "AFM/AUDMA-style stress-relieving bulk fill.",
    },
    "Resin-modified GIC (HEMA-based)": {
        "E": (7.0, 5.0, 9.0), "E_wet": (5.0, 3.5, 7.0), "nu": 0.30,
        "S_pg": (1.5, 1.0, 2.2), "H7": (2.5, 1.5, 4.0), "m": 1.0,
        "bond_MPa": (12.0, 8.0, 20.0),
        "note": "HEMA drives both shrinkage and large water uptake.",
    },
    "Conventional GIC": {
        "E": (10.0, 7.0, 13.0), "E_wet": (8.0, 6.0, 11.0), "nu": 0.30,
        "S_pg": (0.3, 0.1, 0.6), "H7": (1.0, 0.5, 1.6), "m": 2.0,
        "bond_MPa": (5.0, 3.0, 8.0),
        "note": "Acid-base set builds modulus slowly (m = 2).",
    },
}

# DN-GIC is described by its resin fraction phi = covalent (resin) share of
# the matrix, from 0 (pure acid-base ionomer) to 1 (all resin). Its
# properties are interpolated between two end-members. These mixing rules
# are ASSUMPTIONS: the point of the sweep is to find which resin fraction
# balances shrinkage against water expansion, and how sure we can be of it.
DNGIC_ENDMEMBERS = {
    # phi = 0: HEMA-free acid-base ionomer network with the DN-GIC glass
    "ionomer_end": {
        "E": (10.0, 7.0, 13.0), "E_wet": (8.0, 6.0, 11.0),
        "S_pg": (0.3, 0.1, 0.6), "H7": (1.2, 0.6, 2.0), "m": 2.0,
    },
    # phi = 1: urethane / addition-fragmentation / 10-MDP resin, no HEMA
    "resin_end": {
        "E": (12.0, 9.0, 15.0), "E_wet": (11.0, 8.0, 14.0),
        "S_pg": (0.9, 0.6, 1.3), "H7": (0.4, 0.2, 0.8), "m": 1.0,
    },
    "nu": 0.30,
    # Design target from the DN-GIC doc: >= 20 MPa to moist dentin.
    "bond_MPa": (20.0, 12.0, 28.0),
}


def point(p):
    """Return the point estimate of a (value, low, high) tuple or a scalar."""
    return p[0] if isinstance(p, tuple) else p


def dngic_props(phi, ionomer=None, resin=None):
    """Interpolate DN-GIC properties at resin fraction phi.

    `ionomer` / `resin` are dicts of scalar values; if None, the point
    estimates in DNGIC_ENDMEMBERS are used. Modulus build-up exponent m
    is interpolated too (slow acid-base set -> faster radical cure).
    """
    if ionomer is None:
        ionomer = {k: point(v) for k, v in DNGIC_ENDMEMBERS["ionomer_end"].items()}
    if resin is None:
        resin = {k: point(v) for k, v in DNGIC_ENDMEMBERS["resin_end"].items()}
    out = {k: (1 - phi) * ionomer[k] + phi * resin[k] for k in ("E", "E_wet", "S_pg", "H7", "m")}
    out["nu"] = DNGIC_ENDMEMBERS["nu"]
    return out


if __name__ == "__main__":
    print("Restoratives (point estimates):")
    for name, p in RESTORATIVES.items():
        print(f"  {name:52s} E={point(p['E']):5.1f} GPa  S_pg={point(p['S_pg']):.2f}%  "
              f"H7={point(p['H7']):.2f}%  bond={point(p['bond_MPa']):.0f} MPa")
    print("\nDN-GIC interpolation:")
    for phi in (0.0, 0.25, 0.5, 0.75, 1.0):
        d = dngic_props(phi)
        print(f"  phi={phi:.2f}  E={d['E']:.1f}  S_pg={d['S_pg']:.2f}%  H7={d['H7']:.2f}%  "
              f"net(H7-S_pg)={d['H7'] - d['S_pg']:+.2f}%")
