"""Row cleaning rules for ADR regression (Member 2, from Milestone 1)."""

import pandas as pd

def get_domain_invalid_mask(df: pd.DataFrame) -> pd.Series:
    """
    Identify rows violating fundamental domain logic (Rules 1 & 2 in decision note).
    These are fixed, data-independent rules approved for global exclusion.

    Rule 1: ADR >= 5000 (Row 8455: Room A, March 2016 single extreme data-entry typo).
    Rule 2: Ghost bookings with 0 adults AND 0 children AND 0 babies (maintenance holds).

    Parameters
    ----------
    df : pd.DataFrame
        Full normalized H2 dataframe.

    Returns
    -------
    pd.Series
        Boolean series where True indicates an invalid row to be excluded.
    """
    adr = pd.to_numeric(df["ADR"], errors="coerce")
    cond_typo = adr >= 5000

    adults = pd.to_numeric(df["Adults"], errors="coerce").fillna(0)
    children = pd.to_numeric(df["Children"], errors="coerce").fillna(0)
    babies = pd.to_numeric(df["Babies"], errors="coerce").fillna(0)
    cond_ghost = (adults == 0) & (children == 0) & (babies == 0)

    return cond_typo | cond_ghost


def get_train_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """
    Identify distribution-driven outliers (Rules 3 & 4 in decision note).
    Per Section 4.2 of docs/decisions/data-handling-and-split.md, these are
    distribution-dependent trims and must ONLY be applied to the training set.
    """
    adr = pd.to_numeric(df["ADR"], errors="coerce")
    room = df["ReservedRoomType"].astype(str).str.strip()
    segment = df["MarketSegment"].astype(str).str.strip()

    # Rule 3: Online TA micro-rates
    cond_online_ta_bad = (segment == "Online TA") & (adr > 0) & (adr < 10)

    # Rule 4: Room-type price spikes
    cond_room_spikes = (
        (room.isin(["A", "D", "E"]) & (adr > 300)) |
        ((room == "C") & (adr > 200))
    )

    return cond_online_ta_bad | cond_room_spikes
