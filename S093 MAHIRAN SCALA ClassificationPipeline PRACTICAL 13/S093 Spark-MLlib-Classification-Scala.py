from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Create Spark Session
spark = SparkSession.builder \
    .appName("Logistic Regression Classification") \
    .master("local[*]") \
    .getOrCreate()

# Read CSV file
df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("classification_data.csv")

print("INPUT DATA:")
df.show()

# Convert feature into vector
assembler = VectorAssembler(
    inputCols=["age"],
    outputCol="features"
)

# Logistic Regression model
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=10
)

# Create Pipeline
pipeline = Pipeline(
    stages=[assembler, lr]
)

# Split data into training and testing
trainingData, testData = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("TRAINING DATA:")
trainingData.show()

print("TESTING DATA:")
testData.show()

# Train the model
model = pipeline.fit(trainingData)

# Make predictions
predictions = model.transform(testData)

print("PREDICTIONS:")
predictions.select(
    "id",
    "age",
    "label",
    "prediction"
).show()

# Evaluate accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Classification Accuracy:", accuracy)

# Stop Spark
spark.stop()