"""Row-cleaning rules for ADR regression (from my Milestone 1 decision note).

Both functions return True for rows to REMOVE.
They are applied after the split, in src/app/dataio.py.
"""


def get_domain_invalid_mask(df):
    """Rules 1-2: impossible rows. Removed from train, validation and test."""
    typo = df["ADR"] >= 5000  # one data-entry typo (5,400 euros)
    guests = df["Adults"].fillna(0) + df["Children"].fillna(0) + df["Babies"].fillna(0)
    ghost = guests == 0  # booking with nobody staying
    return typo | ghost


def get_train_outlier_mask(df):
    """Rules 3-4: extreme prices. Removed from TRAIN only.

    These rules look at ADR, which is unknown for a new booking,
    so validation and test keep these rows.
    """
    adr = df["ADR"]
    room = df["ReservedRoomType"].astype(str).str.strip()
    segment = df["MarketSegment"].astype(str).str.strip()

    tiny_online_rate = (segment == "Online TA") & (adr > 0) & (adr < 10)
    room_spike = (room.isin(["A", "D", "E"]) & (adr > 300)) | ((room == "C") & (adr > 200))
    return tiny_online_rate | room_spike
