
import pandas as pd

# ==========================================
# Step 1: Load the dataset
# ==========================================
df = pd.read_csv("H2.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# Step 2: Select features for clustering
# ==========================================
clustering_features = [
    "LeadTime",
    "ArrivalDateMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "CustomerType",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]

X_cluster = df[clustering_features].copy()

print("\nSelected features:", len(clustering_features))
print("Selected dataset shape:", X_cluster.shape)


# ==========================================
# Step 3: Check missing values
# ==========================================
print("\nMissing values before treatment:")
print(X_cluster.isnull().sum())


# ==========================================
# Step 4: Handle missing values
# ==========================================
children_median = X_cluster["Children"].median()

X_cluster["Children"] = X_cluster["Children"].fillna(
    children_median
)

print("\nChildren median:", children_median)

print("\nMissing values after treatment:")
print(X_cluster.isnull().sum())


# ==========================================
# Step 5: Verify the dataset
# ==========================================
print("\nFinal dataset shape:", X_cluster.shape)

print("\nTotal missing values:",
      X_cluster.isnull().sum().sum())

print("\nFirst five rows:")
print(X_cluster.head())
print("Missing values after treatment:",
      X_cluster.isnull().sum().sum())

print("Final shape:", X_cluster.shape)