import numpy as np

def circadian_coherence(phases):
    """
    Compute a circadian coherence index from a list/array
    of phase angles (in radians) across treatment cycles.

    Index meaning:
        0 = fully random phases (desynchronized)
        1 = perfectly aligned phases (high coherence)
    """
    phases = np.asarray(phases)
    phases = phases[~np.isnan(phases)]

    if len(phases) == 0:
        return np.nan

    # Mean resultant vector method
    x = np.cos(phases)
    y = np.sin(phases)

    r = np.sqrt(x.mean()**2 + y.mean()**2)
    return float(r)
