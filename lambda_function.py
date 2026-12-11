import json
import urllib.parse
import boto3

s3 = boto3.client("s3")
rekognition = boto3.client("rekognition")

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")


def lambda_handler(event, context):
    # 1. Get the S3 bucket name and uploaded image key
    bucket = event["Records"][0]["s3"]["bucket"]["name"]
    key = urllib.parse.unquote_plus(
        event["Records"][0]["s3"]["object"]["key"], encoding="utf-8"
    )

    # 2. Only process valid images inside 'uploads/' to prevent infinite loops
    if not key.startswith("uploads/") or key.endswith("/"):
        return {"statusCode": 200, "body": "Skipped non-upload object"}

    if not key.lower().endswith(SUPPORTED_EXTENSIONS):
        return {"statusCode": 400, "body": "Unsupported file format"}

    image_ref = {"S3Object": {"Bucket": bucket, "Name": key}}

    # 3. Detect humans, animals, plants, objects, categories, and counts
    label_response = rekognition.detect_labels(
        Image=image_ref,
        MaxLabels=10,
        MinConfidence=75,
    )

    objects_detected = []
    for label in label_response.get("Labels", []):
        categories = [cat["Name"] for cat in label.get("Categories", [])]
        parents = [parent["Name"] for parent in label.get("Parents", [])]

        item = {
            "Label": label["Name"],
            "Confidence": round(label["Confidence"], 2),
            "Category": categories[0] if categories else "General",
        }
        if parents:
            item["SubcategoryOf"] = parents
        if label.get("Instances"):
            item["Count"] = len(label["Instances"])

        objects_detected.append(item)

    # 4. Detect facial details (age range, emotion, smile, eyeglasses) when people are present
    face_response = rekognition.detect_faces(
        Image=image_ref,
        Attributes=["ALL"],
    )

    faces_detected = []
    for face in face_response.get("FaceDetails", []):
        top_emotion = max(face["Emotions"], key=lambda e: e["Confidence"])
        faces_detected.append({
            "EstimatedAgeRange": f"{face['AgeRange']['Low']}-{face['AgeRange']['High']} years",
            "TopEmotion": top_emotion["Type"],
            "EmotionConfidence": round(top_emotion["Confidence"], 2),
            "Smiling": face["Smile"]["Value"],
            "Eyeglasses": face["Eyeglasses"]["Value"],
        })

    # 5. Save the combined JSON report into 'results/'
    output_data = {
        "source_image": key,
        "summary": {
            "total_labels": len(objects_detected),
            "total_faces": len(faces_detected),
        },
        "faces": faces_detected,
        "objects_and_scenes": objects_detected,
    }

    filename = key.split("/")[-1]
    result_key = f"results/{filename}.json"

    s3.put_object(
        Bucket=bucket,
        Key=result_key,
        Body=json.dumps(output_data, indent=2),
        ContentType="application/json",
    )

    return {
        "statusCode": 200,
        "body": json.dumps(f"Detailed analysis saved to {result_key}"),
    }
