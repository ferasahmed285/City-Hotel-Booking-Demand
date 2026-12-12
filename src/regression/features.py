"""Point-in-time feature contract for ADR regression.

Prediction point: when a booking is created.
"""

TARGET = "ADR"

NUMERIC_FEATURES = (
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
)

CATEGORICAL_FEATURES = (
    "ReservedRoomType",
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "DepositType",
    "CustomerType",
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Every column NOT used, with the reason, so the leakage audit can quote it.
EXCLUDED_FEATURES = {
    "ReservationStatus": "Final outcome (Check-Out / Canceled / No-Show), only known at the end",
    "ReservationStatusDate": "Date of that final status, also at the end",
    "IsCanceled": "Whether it gets canceled is in the future",
    "AssignedRoomType": "Room given at check-in, which can be an upgrade. The price is based on the reserved room",
    "BookingChanges": "Counts changes made after creation; it's always 0 at the prediction point",
    "DaysInWaitingList": "Grows after the request is made, so it isn't final at creation",
    "Company": "Over 94% missing, too little data",
    "Agent": "10% missing, 223 IDs with many rare ones; excluded from baseline, tested later as an experiment",
}