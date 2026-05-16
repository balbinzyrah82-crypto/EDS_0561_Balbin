import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.animation import FuncAnimation
from sklearn.cluster import MeanShift
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew


class ThermalInversionAnalyticsPipeline:

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path
        self.raw_dataset = None
        self.cleaned_dataset = None
        self.filtered_dataset = None
        self.clustered_dataset = None

    def ingest_dataset(self):

        try:

            self.raw_dataset = pd.read_csv(self.dataset_path)

            print("Dataset successfully loaded.")

        except FileNotFoundError:

            print("Dataset file was not found.")

        except Exception as ingestion_error:

            print(f"Ingestion Error: {ingestion_error}")

    def clean_dataset(self):

        try:

            dataset = self.raw_dataset.copy()

            dataset = dataset.drop_duplicates()

            numerical_columns = [
                'AQI Value',
                'CO AQI Value',
                'Ozone AQI Value',
                'NO2 AQI Value',
                'PM2.5 AQI Value'
            ]

            for column in numerical_columns:

                dataset[column] = pd.to_numeric(
                    dataset[column],
                    errors='coerce'
                )

            dataset = dataset.dropna()

            z_scores = (
                np.abs(
                    (
                        dataset['CO AQI Value'] -
                        dataset['CO AQI Value'].mean()
                    ) /
                    dataset['CO AQI Value'].std()
                )
            )

            dataset = dataset[z_scores < 3]

            self.cleaned_dataset = dataset

            print("Dataset cleaning completed successfully.")

        except Exception as cleaning_error:

            print(f"Cleaning Error: {cleaning_error}")

    def feature_engineering(self):

        try:

            filtered_dataset = self.cleaned_dataset[
                (
                    self.cleaned_dataset["CO AQI Value"] >
                    self.cleaned_dataset["CO AQI Value"].median()
                )
                &
                (
                    self.cleaned_dataset["Ozone AQI Value"] >
                    self.cleaned_dataset["Ozone AQI Value"].mean()
                )
            ].copy()

            filtered_dataset["Pollution_Load_Index"] = (
                filtered_dataset["CO AQI Value"] +
                filtered_dataset["Ozone AQI Value"] +
                filtered_dataset["NO2 AQI Value"] +
                filtered_dataset["PM2.5 AQI Value"]
            )

            filtered_dataset["CO_Trapping_Index"] = (
                filtered_dataset["CO AQI Value"] /
                (
                    filtered_dataset["Ozone AQI Value"] + 1
                )
            )

            filtered_dataset["Thermal_Inversion_Score"] = (
                filtered_dataset["PM2.5 AQI Value"] *
                filtered_dataset["CO AQI Value"]
            )

            filtered_dataset["Atmospheric_Instability_Index"] = (
                (
                    filtered_dataset["PM2.5 AQI Value"] +
                    filtered_dataset["NO2 AQI Value"]
                ) /
                (
                    filtered_dataset["Ozone AQI Value"] + 1
                )
            )

            self.filtered_dataset = filtered_dataset

            print("Feature engineering completed successfully.")

        except Exception as feature_error:

            print(f"Feature Engineering Error: {feature_error}")

    def descriptive_statistics(self):

        try:

            print("\n===== DESCRIPTIVE STATISTICS =====\n")

            target_columns = [
                "CO AQI Value",
                "PM2.5 AQI Value",
                "Pollution_Load_Index",
                "Thermal_Inversion_Score"
            ]

            for column in target_columns:

                print(f"\nStatistics for: {column}")

                print(
                    f"Mean: "
                    f"{np.mean(self.filtered_dataset[column])}"
                )

                print(
                    f"Median: "
                    f"{np.median(self.filtered_dataset[column])}"
                )

                print(
                    f"Standard Deviation: "
                    f"{np.std(self.filtered_dataset[column])}"
                )

                print(
                    f"Variance: "
                    f"{np.var(self.filtered_dataset[column])}"
                )

                print(
                    f"Skewness: "
                    f"{skew(self.filtered_dataset[column])}"
                )

        except Exception as statistics_error:

            print(f"Statistics Error: {statistics_error}")

    def correlation_analysis(self):

        correlation_columns = [
            "CO AQI Value",
            "Ozone AQI Value",
            "NO2 AQI Value",
            "PM2.5 AQI Value",
            "Pollution_Load_Index",
            "Thermal_Inversion_Score",
            "Atmospheric_Instability_Index"
        ]

        correlation_matrix = (
            self.filtered_dataset[
                correlation_columns
            ].corr()
        )

        print(correlation_matrix)

        return correlation_matrix

    def clustering_analysis(self):

        sampled_dataset = self.filtered_dataset.sample(
            n=min(2500, len(self.filtered_dataset)),
            random_state=42
        ).copy()

        clustering_features = [
            "CO AQI Value",
            "Ozone AQI Value",
            "PM2.5 AQI Value",
            "Thermal_Inversion_Score",
            "Pollution_Load_Index"
        ]

        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(
            sampled_dataset[clustering_features]
        )

        meanshift_model = MeanShift(
            bandwidth=2.0,
            bin_seeding=True
        )

        sampled_dataset["MeanShift Cluster"] = (
            meanshift_model.fit_predict(
                scaled_features
            )
        )

        self.clustered_dataset = sampled_dataset

        print("MeanShift clustering completed.")

    def visualization_suite(self):

        plt.figure(figsize=(10, 6))

        scatter_plot = plt.scatter(
            self.clustered_dataset["CO AQI Value"],
            self.clustered_dataset["PM2.5 AQI Value"],
            c=self.clustered_dataset["MeanShift Cluster"]
        )

        plt.title(
            "MeanShift Clustering for Thermal Inversion "
            "and CO Trapping"
        )

        plt.xlabel("CO AQI Value")
        plt.ylabel("PM2.5 AQI Value")

        plt.colorbar(scatter_plot)

        plt.savefig(
            "outputs/meanshift_cluster.png"
        )

        plt.close()

    def execute_pipeline(self):

        self.ingest_dataset()
        self.clean_dataset()
        self.feature_engineering()
        self.descriptive_statistics()
        self.correlation_analysis()
        self.clustering_analysis()
        self.visualization_suite()

        print("Pipeline execution completed.")


if __name__ == "__main__":

    analytics_pipeline = (
        ThermalInversionAnalyticsPipeline(
            dataset_path="data/dataset_cleaned.csv"
        )
    )

    analytics_pipeline.execute_pipeline()
