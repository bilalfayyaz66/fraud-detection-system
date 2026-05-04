import os
import kfp


KFP_ENDPOINT = os.getenv("KFP_ENDPOINT", "http://localhost:8080")
PIPELINE_PACKAGE = os.getenv("PIPELINE_PACKAGE", "fraud_detection_pipeline.yaml")


def main():
    print("Connecting to Kubeflow Pipelines:", KFP_ENDPOINT)

    client = kfp.Client(host=KFP_ENDPOINT)

    run = client.create_run_from_pipeline_package(
        pipeline_file=PIPELINE_PACKAGE,
        arguments={
            "accuracy_threshold": 0.90
        },
        experiment_name="fraud-detection-cicd"
    )

    print("Kubeflow pipeline triggered.")
    print("Run ID:", run.run_id)


if __name__ == "__main__":
    main()