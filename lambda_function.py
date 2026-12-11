import json
import urllib.parse
import boto3

s3 = boto3.client("s3")
rekognition = boto3.client("rekognition")

def lambda_handler(event, context):
    # Extract bucket name and file key from the S3 upload event
    bucket = event["Records"][0]["s3"]["bucket"]["name"]
    key = urllib.parse.unquote_plus(event["Records"][0]["s3"]["object"]["key"])

    # Call Amazon Rekognition DetectLabels API
    response = rekognition.detect_labels(
        Image={"S3Object": {"Bucket": bucket, "Name": key}},
        MaxLabels=10,
        MinConfidence=75
    )

    labels = [
        {"Name": label["Name"], "Confidence": round(label["Confidence"], 2)}
        for label in response["Labels"]
    ]

    print(f"Detected labels for {key}: {json.dumps(labels, indent=2)}")

    # Save results to a separate folder to avoid re-triggering Lambda
    filename = key.split("/")[-1]
    output_key = f"results/{filename}.json"
    
    s3.put_object(
        Bucket=bucket,
        Key=output_key,
        Body=json.dumps({"image": key, "labels": labels}, indent=2),
        ContentType="application/json"
    )

    return {
        "statusCode": 200,
        "body": json.dumps({"image": key, "labels": labels})
    }