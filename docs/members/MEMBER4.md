Software Libraries and Tools

The clustering analysis was implemented in Python using several libraries for data manipulation, preprocessing, visualization, and model evaluation.

Pandas and NumPy were used to support data handling and numerical operations, while Matplotlib was used to generate plots for analyzing and presenting the clustering results. The PyYAML library was used to load the project configuration from the config.yaml file, and pathlib.Path supported file and directory management.

Scikit-learn provided the main tools for data preprocessing and clustering. SimpleImputer was used to handle missing values, StandardScaler supported numerical feature scaling, and OneHotEncoder enabled categorical features to be represented numerically. ColumnTransformer and Pipeline were imported to organize preprocessing operations into a structured workflow. FunctionTransformer supported the application of custom transformations.

For clustering, K-Means was used as the primary algorithm, while Agglomerative Clustering provided an alternative for comparison. Principal Component Analysis (PCA) was used to reduce the feature space to two dimensions for visualization. Finally, the Silhouette Score, Davies–Bouldin Index, and Adjusted Rand Index (ARI) were used to evaluate clustering quality and stability.

1\. Configuration Loading and Validation

The analysis begins by loading and validating the project configuration from a YAML file. The pathlib library is used to determine the directory containing the Python script and construct the path to config.yaml. This approach allows the configuration file to be located relative to the script rather than relying on a manually specified absolute path.

Before loading the configuration, the program checks whether the file exists. The yaml.safe\_load() function then reads the YAML content and converts it into Python objects. The resulting configuration is validated to ensure that it is a non-empty dictionary.

The program also defines a list of required configuration sections covering project information, file paths, data cleaning, feature engineering, preprocessing, clustering, stability analysis, and feature-selection decisions. A validation step identifies any missing sections and raises an informative error if the configuration is incomplete.

This validation process improves the reliability and maintainability of the analysis by detecting configuration problems before the data-processing and clustering stages begin. Successful validation is confirmed by the message Configuration loaded successfully.



2\. Configuration Variables and File Management

After validating the configuration file, the program initializes the variables required for the clustering workflow. The random state and a predefined list of random seeds are retrieved from the configuration to support reproducible experiments and evaluate the stability of the clustering results across different initializations.

The dataset path is constructed using the script's base directory and the configured data filename, H2.csv. Similarly, the output directory is defined using the configured output path, allowing the generated results to be stored in a consistent project location.

The program then creates the output directory using Path.mkdir() with parents=True and exist\_ok=True. These options allow the directory and any missing parent directories to be created when necessary, while avoiding an error if the directory already exists.

This configuration-based approach improves portability, organization, and maintainability by separating file paths and randomization settings from the main analysis logic.

Analysis Sampling and Visualization Settings

The analysis configuration specifies maximum sample sizes for clustering metric evaluation, Principal Component Analysis (PCA), and Agglomerative Clustering. Sampling can reduce computational time and memory requirements when evaluating clustering performance or comparing algorithms on a large dataset. The PCA sample is used to support dimensionality reduction and visualization, while the Agglomerative Clustering sample enables a more computationally manageable comparison with K-Means. In addition, the plot resolution is configured through the dots-per-inch (DPI) parameter to control the quality of the generated figures. These settings improve computational efficiency and provide consistent visualization quality throughout the analysis.

K-Means Configuration and Model Selection

The K-Means configuration defines the baseline number of clusters and the range of cluster counts evaluated during optimization. It also specifies the cluster counts used for stability analysis and the acceptance thresholds for stability and minimum cluster size. The n\_init parameter is configured separately for optimization, final model fitting, stability testing, and algorithm comparison. This allows the clustering procedure to use consistent, stage-specific settings while reducing sensitivity to random centroid initialization. The final cluster count is selected by considering the configured selection criteria alongside clustering evaluation metrics and the practical usefulness of the resulting groups.

Data Cleaning Configuration

The data-cleaning configuration defines the guest-related columns used to identify reservations without any guests, the acceptable minimum and maximum values for Average Daily Rate (ADR), and the values treated as missing during preprocessing. These settings support the removal of invalid reservations and the identification of potentially invalid daily rates before clustering. In the executed analysis, 167 reservations with no guests were removed, while no records were excluded due to invalid ADR values. Defining these rules in a configuration file also makes the cleaning procedure easier to maintain and reproduce.

Outlier Detection and Skewness Handling

The outlier configuration defines the multiplier used by the Interquartile Range (IQR) method, the skewness threshold used to identify variables that may benefit from logarithmic transformation, and the list of candidate variables for such transformations. These settings support the identification of unusually large or small observations and help reduce the influence of strongly skewed distributions on distance-based clustering. In this analysis, the log1p transformation was applied to LeadTime, TotalStay, PreviousCancellations, and PreviousBookingsNotCanceled. This transformation accommodates zero values while reducing the influence of large observations. The exact treatment of detected outliers depends on the corresponding preprocessing implementation.

PCA and Agglomerative Clustering Settings

The PCA configuration specifies the number of principal components used to reduce the dimensionality of the data for visualization. The Agglomerative Clustering configuration defines the linkage methods and the minimum and maximum numbers of clusters evaluated. These settings enable the comparison of different hierarchical clustering configurations with K-Means using clustering evaluation metrics and cluster-size distributions.

Dataset Loading and Initial Validation

The dataset was loaded from the CSV file using the Pandas library. Before reading the data, the script verified that the dataset file existed at the configured path and raised a descriptive error if it was missing. The initial dataset dimensions were then recorded to establish a baseline for subsequent preprocessing. The original dataset contained 79,330 records and 31 columns. Finally, leading and trailing whitespace was removed from column names to ensure consistent and reliable feature access throughout the analysis.

Text Cleaning and Missing-Value Standardization

Textual columns were identified and standardized by converting their values to a consistent string type and removing leading and trailing whitespace. This step reduces inconsistencies that could cause equivalent categorical values to be treated as different categories during feature encoding. In addition, predefined representations of missing data were replaced with NaN, providing a consistent format for subsequent missing-value handling. These operations standardize the dataset without directly removing records containing missing values.

Removal of Reservations Without Guests

Reservations with no recorded guests were removed before the clustering analysis. The procedure first verified that the cleaning option was enabled and that the required guest-count columns were available. The Adults, Children, and Babies columns were converted to numeric values, with non-numeric entries coerced to missing values. The total number of guests was then calculated for each reservation, treating missing guest counts as zero for this calculation. Records with a calculated total of zero were excluded. This procedure removed 167 records, reducing the dataset from 79,330 to 79,163 rows.

Validation of Average Daily Rate (ADR)

The Average Daily Rate (ADR) variable was validated when the corresponding cleaning option was enabled and the column was available. ADR values were converted to numeric format, and records with non-missing values below the configured minimum or above the configured maximum were identified as invalid and removed. The dataset index was then reset, and the resulting dimensions were recorded. In the executed analysis, no records were removed due to invalid ADR values. Following the cleaning steps, the dataset contained 79,163 records and 31 columns.

&#x20;

Feature Engineering: Total Stay Duration

Feature engineering was used to derive additional variables from the original hotel-booking attributes. The TotalStay feature was created when enabled in the configuration file and when both required stay-duration columns were available. The values in StaysInWeekendNights and StaysInWeekNights were converted to numeric format and summed to calculate the total number of nights for each reservation. This feature provides a more direct representation of reservation duration and supports the identification of booking patterns associated with shorter or longer stays. Values that could not be converted to numeric format were coerced to missing values for subsequent preprocessing.

Feature Engineering: Total Number of Guests

A derived feature named TotalGuests was created to represent the total number of people associated with each reservation. When enabled in the configuration and when the required columns were available, the feature was calculated by summing the numbers of adults, children, and babies. Missing values in these three columns were treated as zero for this calculation. This variable provides a direct measure of reservation party size and can support descriptive analysis of booking patterns. However, TotalGuests was excluded from the final clustering feature set in this analysis.

Feature Engineering: Company Association

A binary feature named HasCompany was created to indicate whether a reservation had an associated company record. When enabled in the configuration file and when the specified source column was available, the feature was generated by checking whether the company field contained a non-missing value. Reservations with a recorded company value were assigned 1, while reservations with a missing company value were assigned 0. This transformation converted company-related information into a simple numerical indicator that could support the analysis of booking patterns. The feature was subsequently included among the categorical variables considered during clustering preprocessing.

Feature Engineering: Agent Association

A binary feature named HasAgent was created to indicate whether a reservation had a recorded booking agent. When enabled in the configuration file and when the specified source column was available, the feature was generated by checking whether the agent field contained a non-missing value. Reservations with a recorded agent value were assigned 1, whereas reservations with a missing agent value were assigned 0. This transformation converted agent-related information into a numerical indicator that could be used to examine differences in booking patterns during clustering. A value of 0 indicates that no agent was recorded in the dataset, rather than necessarily confirming that no intermediary was involved.

Feature Engineering: Special Requests

A binary feature named HasSpecialRequests was created to indicate whether a reservation included any recorded special requests. When enabled in the configuration file and when the source column was available, the original TotalOfSpecialRequests values were converted to numeric data. Values that could not be converted, as well as missing values, were treated as zero. The feature was then assigned a value of 1 when the number of special requests was greater than zero and 0 otherwise. This transformation provided a simplified indicator of additional customer requirements that could support descriptive analysis of booking patterns. However, treating missing values as zero assumes that an unrecorded value represents no special requests, which may not always be accurate.

Selection of Clustering Features

The clustering features were organized into three groups using the project configuration file: numerical features, categorical features, and excluded features. Numerical variables included booking lead time, total length of stay, guest counts, previous booking and cancellation records, and average daily rate. Categorical variables represented booking characteristics such as arrival month, meal plan, market segment, distribution channel, repeated-guest status, reserved room type, deposit type, customer type, and the presence of company or agent records. A separate list identified variables excluded from the clustering process, including reservation status information, assigned room type, booking changes, parking requirements, the original special-request count, its derived indicator, total guest count, and the separate weekday and weekend stay durations. This feature organization established a consistent basis for subsequent preprocessing and clustering while reducing the use of potentially redundant or unsuitable variables. The lists were copied from the configuration file so that feature selection could be managed and modified independently of the main analysis code.

Validation and Finalization of Clustering Features

After the initial feature selection, the numerical and categorical feature lists were filtered to retain only variables present in the dataset. The two lists were then combined into a single collection of clustering features. A validation check was implemented to stop execution if fewer than two features were available, preventing the analysis from proceeding with an insufficient input set. Finally, the numerical, categorical, and excluded feature lists were printed to facilitate inspection and verification of the selected variables. This step ensured that the subsequent preprocessing pipeline operated on available dataset columns and followed the intended feature-selection configuration.

Saving the Selected Features and Preparing the Clustering Dataset

The selected clustering features were documented in a CSV file named selected\_clustering\_features.csv. The file contains the name and type of each selected variable, classifying it as either numerical or categorical. The dataset was then restricted to these selected columns and copied into a separate DataFrame, X\_cluster, to serve as the input for subsequent preprocessing and clustering. The resulting dataset contained 79,163 reservations and 18 selected features before preprocessing, comprising eight numerical and ten categorical variables. At this stage, the data had not yet undergone the transformations required for clustering, such as categorical encoding and numerical feature scaling.

Skewness and Outlier Analysis

An exploratory skewness and outlier analysis was performed on the numerical variables to assess their distributions and identify potentially influential observations before clustering. Numerical columns were extracted from the cleaned dataset, and missing values were excluded from the distribution calculations while their counts were retained for reporting. For each numerical feature, the first quartile (Q1), third quartile (Q3), and interquartile range (IQR) were calculated. The lower and upper outlier boundaries were then determined using the configured IQR multiplier, with observations outside these boundaries classified as potential outliers. Both the number and percentage of detected outliers were recorded for each feature.

In addition, skewness was calculated for each numerical variable to quantify the degree and direction of distributional asymmetry. The resulting analysis table was sorted according to the absolute skewness value, allowing highly skewed variables to be identified for potential transformation. This analysis supported subsequent preprocessing decisions, including the application of logarithmic transformation to selected highly skewed variables. The complete results were saved in skewness\_outlier\_analysis.csv for reproducibility and reporting.

Numerical Distribution Visualization

Histograms were generated for the numerical features selected for clustering to visually examine their distributions before the clustering stage. Only numerical variables available in the cleaned dataset were included. The plots were arranged in a multi-panel layout with three histograms per row, and each histogram used 40 bins to represent the frequency distribution of the corresponding feature. Missing or non-numeric values were excluded from the plotted observations. Each subplot was labeled with the feature name and frequency axis to facilitate interpretation of the distributions. The complete visualization was saved as clustering\_numeric\_distributions.png in the clustering output directory and was used to support the assessment of distributional characteristics and potential skewness before preprocessing.

&#x20;

Figure 1:Distributions of Numerical Features Used in the Clustering Analysis

Selection of Log-Transformed Numerical Features

As part of the preprocessing stage, numerical features were evaluated to determine whether logarithmic transformation was appropriate. Only variables specified as log-transformation candidates and included in the selected numerical clustering features were considered. For each candidate, missing and non-numeric values were excluded from the skewness assessment. A feature was selected for transformation when all valid observations were non-negative and the absolute skewness exceeded the predefined threshold. This approach ensured that logarithmic transformation was applied selectively to highly skewed variables rather than uniformly to all numerical features.

Based on these criteria, LeadTime, TotalStay, PreviousCancellations, and PreviousBookingsNotCanceled were selected for log1p transformation, while Adults, Children, Babies, and ADR remained as regular numerical features. The transformation was intended to reduce the influence of highly skewed distributions and extreme values before distance-based clustering.

Preprocessing of Regular Numerical Features

A preprocessing pipeline was established for numerical features that did not require logarithmic transformation. The pipeline first applied a SimpleImputer using the numerical imputation strategy specified in the configuration file to handle missing observations. The imputed features were then standardized using StandardScaler, producing variables with approximately zero mean and unit variance. This standardization was particularly important for K-Means clustering because the algorithm relies on distance calculations, and numerical variables with larger scales could otherwise disproportionately influence cluster formation. The resulting pipeline ensured that missing-value handling and feature scaling were applied consistently to all regular numerical variables.

Preprocessing of Skewed Numerical Features

A separate preprocessing pipeline was implemented for numerical features selected for logarithmic transformation. First, missing values were handled using a SimpleImputer, with the imputation strategy specified in the project configuration file. Next, the log1p transformation, defined as (\\ln(1+x)), was applied to reduce the influence of highly skewed distributions while accommodating zero-valued observations. Finally, StandardScaler was used to standardize the transformed features before clustering. This pipeline was applied to LeadTime, TotalStay, PreviousCancellations, and PreviousBookingsNotCanceled, helping reduce scale differences and the influence of extreme values on distance-based clustering.

Preprocessing of Categorical Features

Categorical features were processed using a dedicated pipeline consisting of missing-value imputation followed by one-hot encoding. The imputation strategy and fill value were retrieved from the project configuration file to ensure consistent preprocessing. Subsequently, OneHotEncoder transformed categorical variables into numerical indicator columns suitable for distance-based clustering. The encoder was configured to handle previously unseen categories according to the specified setting and to group infrequent categories when the configured minimum-frequency threshold was met. This approach enabled categorical booking attributes, such as market segment, distribution channel, meal plan, and deposit type, to be incorporated into the clustering analysis without imposing an artificial numerical order on their categories.

Integration of Preprocessing Pipelines

A ColumnTransformer was used to integrate the three preprocessing pipelines and apply each transformation to its designated feature group. Regular numerical features underwent missing-value imputation and standardization, while selected skewed numerical features were additionally transformed using the logarithmic function (\\ln(1+x)). Categorical features were imputed and converted into numerical indicator variables through one-hot encoding. The transformed outputs were combined into a single numerical feature matrix, which was converted to a floating-point NumPy array. A validation check was then performed to ensure that the processed matrix contained no missing or infinite values. The resulting matrix was prepared for subsequent clustering analysis, while the selected input features were saved separately as clustering\_input\_features.csv for reference.

Clustering Evaluation Metrics

Helper functions were developed to support the evaluation and comparison of clustering results. A reproducible random sampling procedure was implemented to reduce the computational cost of metric calculation when the dataset exceeded a predefined sample-size limit. Clustering quality was assessed using the Silhouette Score and the Davies–Bouldin Index. The Silhouette Score measures how well observations fit within their assigned clusters relative to other clusters, with higher values generally indicating better separation. In contrast, lower Davies–Bouldin values generally indicate more compact and better-separated clusters. Additional functions calculated the number of clusters and the percentages of observations belonging to the smallest and largest clusters. These statistics provided complementary information about cluster quality and size imbalance, preventing the evaluation from relying on a single metric.

Baseline K-Means Clustering

An initial K-Means model was established using three clusters ((K=3)) to provide a baseline for subsequent model evaluation and comparison. The model was fitted to the preprocessed feature matrix using a fixed random seed and multiple initializations to improve reproducibility and reduce sensitivity to initial centroid placement. Each booking was assigned to one of the three clusters. Model quality was evaluated using the Silhouette Score and the Davies–Bouldin Index, while cluster-size statistics were calculated to examine the distribution of bookings across the resulting groups. The baseline model achieved a Silhouette Score of 0.3259 and a Davies–Bouldin Index of 1.2399. The cluster sizes were 73,058, 5,078, and 1,027 bookings, respectively, indicating a strongly imbalanced distribution. These results served as a reference point for the subsequent optimization of the number of clusters.

K-Means Optimization

K-Means optimization was performed by evaluating candidate cluster counts ranging from (K=2) to (K=10). For each value of (K), a separate model was fitted to the preprocessed dataset using consistent randomization and initialization settings. The resulting assignments were evaluated using the Silhouette Score and Davies–Bouldin Index, while the within-cluster sum of squared distances (Inertia) was recorded to support the elbow method. Cluster-size statistics were also calculated to identify highly imbalanced solutions. The results showed that no single value of (K) was optimal across all evaluation criteria. Although (K=2) achieved the highest Silhouette Score among the tested configurations, it produced a highly imbalanced partition in which the largest cluster contained approximately 92.6% of the bookings. Therefore, the final cluster count required consideration of cluster quality, size distribution, and stability rather than relying exclusively on a single metric.

Elbow Method

The Elbow Method was used to examine the relationship between the number of clusters ((K)) and the K-Means inertia, defined as the within-cluster sum of squared distances. The inertia values obtained for candidate cluster counts from (K=2) to (K=10) were plotted to identify a potential elbow point, where the reduction in inertia begins to diminish as additional clusters are introduced. This method provides a useful indication of the trade-off between cluster compactness and model complexity. However, because the elbow may not be clearly defined, the resulting plot was considered alongside additional clustering evaluation metrics and stability analysis when selecting the final number of clusters.

Silhouette Score Analysis

The Silhouette Score was plotted for candidate cluster counts ranging from (K=2) to (K=10) to evaluate the separation and cohesion of the resulting clusters. Higher Silhouette Scores generally indicate that observations are more appropriately assigned to their respective clusters and are better separated from neighboring clusters. In this analysis, (K=2) achieved the highest Silhouette Score of approximately 0.3572, followed by (K=3) at approximately 0.3259. However, the highest score did not automatically determine the final cluster count, because the two-cluster solution was highly imbalanced. Therefore, the Silhouette analysis was considered together with cluster-size statistics and stability results to support a more comprehensive model-selection decision.

Davies–Bouldin Index Analysis

The Davies–Bouldin Index was plotted for candidate K-Means solutions ranging from (K=2) to (K=10). This metric evaluates the similarity between clusters by considering their within-cluster dispersion relative to the separation between cluster centers. Lower values generally indicate more compact and better-separated clusters. Among the evaluated configurations, (K=3) achieved a Davies–Bouldin Index of approximately 1.2399. However, this result was not considered sufficient on its own to determine the final cluster count, because the corresponding cluster-size distribution was highly imbalanced. Accordingly, the Davies–Bouldin Index was interpreted alongside the Elbow Method, Silhouette Score, cluster-size statistics, and stability analysis.



&#x20;

Figure 2:Silhouette Score for K-Means clustering across candidate cluster counts

K-Means Stability Analysis

A stability analysis was conducted to evaluate the sensitivity of K-Means clustering to different random initializations. For each candidate cluster count specified in the configuration, the algorithm was executed using multiple random seeds while keeping the processed dataset and other clustering settings consistent. The resulting cluster assignments were compared pairwise using the Adjusted Rand Index (ARI), and the mean, minimum, and maximum ARI values were recorded for each value of (K).

The results indicated that the five-cluster solution achieved a mean, minimum, and maximum ARI of 1.000, demonstrating identical partitioning across the tested random seeds. In comparison, the two- and three-cluster solutions exhibited lower mean ARI values and substantial variation between runs. This stability evidence supported the selection of (K=5), although the final decision was also considered alongside cluster quality metrics and cluster-size distributions.

&#x20;

Final Selection of the Number of Clusters

The final number of clusters was selected by combining clustering-quality metrics, stability measures, and cluster-size constraints. The K-Means optimization results were merged with the stability analysis using the candidate value of (K) as the common key. Candidate solutions were first assessed against predefined thresholds for mean and minimum Adjusted Rand Index (ARI), as well as a minimum acceptable cluster-size percentage. Among the eligible solutions, the selection procedure prioritized the highest Silhouette Score, using the Davies–Bouldin Index as a secondary criterion, with lower values preferred. If no candidate satisfied all the primary conditions, a hierarchical fallback procedure was applied using less restrictive criteria. The selected value of (K) was then recorded, and the complete selection table was exported for further analysis and reporting.

&#x20;



Cluster Profiling

Cluster profiling was performed to characterize the booking groups produced by the final K-Means model. First, the number and percentage of booking records in each cluster were calculated to examine the distribution of observations across the identified groups. Next, numerical features available in the dataset were summarized separately for each cluster using both median and mean values. The median provides a measure of central tendency that is less sensitive to extreme observations, whereas the mean represents the arithmetic average of each feature. The cluster-size statistics, numerical medians, and numerical means were exported to separate CSV files for further comparison and interpretation. These summaries provide a quantitative basis for identifying differences among clusters in terms of booking lead time, length of stay, guest characteristics, cancellation history, and average daily rate.

Categorical Cluster Profiling

Categorical cluster profiling was conducted to identify the most frequent category for each selected categorical feature within each cluster. The booking records were grouped according to their assigned cluster, and the mode of each categorical variable was calculated while excluding missing values. If no valid category was available, the feature was recorded as “Unknown.” The resulting profile was exported to a CSV file to facilitate comparisons between clusters in terms of meal preferences, market segments, distribution channels, deposit types, customer types, and other booking-related characteristics. In addition, a separate file containing the row index and cluster assignment of each booking was generated to support traceability and further analysis.

PCA Visualization of the Final Clusters

Principal Component Analysis (PCA) was used to visualize the final K-Means clustering results in a two-dimensional space. A reproducible random sample was selected when the processed dataset exceeded the configured sample limit, and the corresponding cluster labels were retained for visualization. PCA was then applied to the preprocessed features to project the observations onto the first two principal components. Each observation was plotted according to its PC1 and PC2 coordinates, with different colors representing the five clusters. The resulting visualization provides a qualitative view of the distribution and potential overlap of the identified groups. The first two principal components explained 29.69% of the total variance, indicating that the two-dimensional plot captures only part of the information contained in the original feature space. Therefore, the visualization was interpreted as a supplementary diagnostic tool rather than a definitive measure of clustering quality. The plot and its corresponding coordinates were saved for reporting and further analysis.

&#x20;

Figure 3:PCA Visualization of the Final K-Means Clusters

Final K-Means Stability Test

A final stability test was performed to verify the reproducibility of the selected K-Means solution. The model was fitted to the complete preprocessed dataset using the selected number of clusters and multiple random seeds. The resulting cluster assignments were compared pairwise using the Adjusted Rand Index (ARI). For the selected five-cluster solution, all pairwise comparisons across the tested seeds achieved an ARI of 1.000, indicating identical partitions across these runs. This result provides evidence that the final clustering solution was robust to the tested random initializations. The pairwise stability results were saved for documentation and verification.

Comparison with Agglomerative Clustering

Agglomerative Clustering was evaluated as an alternative to K-Means using a reproducibly selected sample of the preprocessed booking data when the full dataset exceeded the configured sample limit. Multiple linkage methods and cluster counts were tested. Each resulting partition was evaluated using the Silhouette Score, Davies–Bouldin Index, and cluster-size statistics. For the five-cluster solution, Ward linkage achieved a Silhouette Score of approximately 0.2152, compared with 0.1984 for the K-Means solution in the algorithm comparison. However, K-Means achieved a slightly lower Davies–Bouldin Index and a slightly larger smallest cluster. Other linkage methods produced highly imbalanced cluster sizes in some configurations, demonstrating that clustering quality cannot be assessed using a single metric. Overall, the comparison highlighted trade-offs between cluster separation, compactness, and size balance rather than establishing one algorithm as universally superior.

&#x20;

&#x20;Comparison Between K-Means and Agglomerative-Ward Clustering

K-Means and Agglomerative Clustering with Ward linkage were evaluated using the same preprocessed data sample and the same number of clusters to ensure a consistent comparison. The K-Means model was initialized using a fixed random seed and multiple initializations, while the Agglomerative model used Ward linkage to minimize the increase in within-cluster variance during successive merges. Both algorithms were evaluated using the Silhouette Score, Davies–Bouldin Index, and cluster-size statistics, including the minimum and maximum cluster proportions. The results were saved in algorithm\_comparison.csv to support a quantitative comparison of clustering quality and cluster-size balance.

&#x20;

Configuration Documentation and Final Validation

The final stage of the clustering pipeline documents the feature-selection decisions and the configuration parameters used throughout the analysis. The feature-decision table records each feature, the corresponding decision, and its justification, while the configuration summary stores key settings, including the selected number of clusters, stability thresholds, cluster-size constraints, and sample limits. Both outputs are exported as CSV files to improve reproducibility and facilitate methodological review.

Final validation checks are then performed to verify that the number of cluster labels matches the number of dataset records, the preprocessed feature matrix contains no NaN or infinite values, and every booking has a valid cluster assignment. The script subsequently reports the dataset size, number of selected features, processed matrix dimensions, selected cluster count, and final number of clusters. These checks help identify inconsistencies and confirm the structural integrity of the clustering outputs.





