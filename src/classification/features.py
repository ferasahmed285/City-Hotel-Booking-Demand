"""Point-in-time feature contract for cancellation prediction.

The prediction is made when a booking is created. Keep this list conservative:
it contains only booking details and customer history available at creation.
"""

TARGET = "IsCanceled"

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
)

CATEGORICAL_FEATURES = (
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "CustomerType",
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# These fields are unavailable at booking creation or directly encode the
# eventual outcome. ADR, parking and special requests are also omitted to keep
# the initial prediction point conservative and avoid fields that may be
# finalized/updated after reservation.
EXCLUDED_FEATURES = {
    "ReservationStatus": "Directly determines IsCanceled in this dataset.",
    "ReservationStatusDate": "Records the final status event date.",
    "AssignedRoomType": "Room assignment may occur after the booking is made.",
    "BookingChanges": "Counts changes made after initial booking.",
    "DaysInWaitingList": "Reflects time spent waiting after the request.",
    "ADR": "Conservative choice: rate may be finalized or updated later.",
    "RequiredCarParkingSpaces": "May be added or changed after booking.",
    "TotalOfSpecialRequests": "May be added or changed after booking.",
    "Company": "95.3% missing in H2; excluded from the initial model.",
}
