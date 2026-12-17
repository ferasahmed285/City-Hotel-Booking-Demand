"""Which columns the ADR model may use.

Prediction point: the moment a booking is created.
A column is allowed only if its value is already known at that moment.
"""

TARGET = "ADR"  # what we predict: average daily rate in euros

# Numbers known at booking time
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

# Categories known at booking time
CATEGORICAL_FEATURES = (
    "ReservedRoomType",
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "DepositType",
    "CustomerType",
    "Agent",  # kept because removing it raises validation MAE 9.03 -> 11.12 (ablation)
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns we do NOT use, and why
EXCLUDED_FEATURES = {
    "ReservationStatus": "final outcome, only known after the stay",
    "ReservationStatusDate": "date of that final outcome",
    "IsCanceled": "future outcome (and the classification target)",
    "AssignedRoomType": "given at check-in, may be an upgrade",
    "BookingChanges": "counts changes made after creation",
    "DaysInWaitingList": "keeps growing after the booking is made",
    "Company": "more than 94% missing",
}
