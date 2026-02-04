# AI-Ready Agentic Data Platform (Open-Source, Local) 

A fully working local data platform that generates streaming data, ingests via Kafka, processes with Spark, stores in Delta Lake, creates ML features, trains models, and allows an LLM agent to answer questions using SQL over the data.

**All tools are 100% free and open-source. Runs entirely on local infrastructure.**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        AI-READY AGENTIC DATA PLATFORM                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐   │
│  │   Event      │───▶│    Kafka     │───▶│     Spark Structured         │   │
│  │  Generator   │    │   Broker     │    │       Streaming              │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────────┘   │
│                                                      │                       │
│                                                      ▼                       │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         DELTA LAKE (Medallion Architecture)            │ │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                │ │
│  │  │   BRONZE    │───▶│   SILVER    │───▶│    GOLD     │                │ │
│  │  │  (Raw Data) │    │  (Cleaned)  │    │ (Aggregates)│                │ │
│  │  └─────────────┘    └─────────────┘    └─────────────┘                │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                │                     │                       │
│                                ▼                     ▼                       │
│  ┌──────────────────────────────────┐    ┌───────────────────────────────┐  │
│  │       Feature Engineering        │    │        AI Agent (LLM)         │  │
│  │     /data/features/user_features │    │    Ollama + Mistral/Phi-2     │  │
│  └──────────────────────────────────┘    │    LangChain + SQL Tools      │  │
│                   │                       └───────────────────────────────┘  │
│                   ▼                                                          │
│  ┌──────────────────────────────────┐    ┌───────────────────────────────┐  │
│  │      ML Training Pipeline        │    │     Apache Airflow            │  │
│  │   Logistic Regression (sklearn)  │    │     Orchestration DAGs        │  │
│  └──────────────────────────────────┘    └───────────────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Tech Stack

| Component | Technology |
|-----------|------------|
| Event Generation | Python 3.10+ |
| Message Queue | Apache Kafka |
| Stream Processing | Apache Spark Structured Streaming |
| Data Lake | Delta Lake (Bronze/Silver/Gold) |
| Feature Store | Delta Lake tables |
| Machine Learning | scikit-learn |
| LLM | Ollama (Mistral/Phi-2) |
| Agent Framework | LangChain |
| Orchestration | Apache Airflow |
| Infrastructure | Docker & Docker Compose |

---

## 📊 Event Schema

The platform processes e-commerce events with the following schema:

```json
{
  "user_id": int,
  "product_id": int,
  "event_type": "view | cart | purchase",
  "price": float,
  "timestamp": "ISO-8601 string"
}
```

### Schema Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `user_id` | integer | Unique identifier for the user performing the action |
| `product_id` | integer | Unique identifier for the product being interacted with |
| `event_type` | string | Type of event: `view` (product viewed), `cart` (added to cart), or `purchase` (item purchased) |
| `price` | float | Price of the transaction. **0.0 for view/cart events**, **> 0 for purchase events** |
| `timestamp` | string | ISO-8601 formatted timestamp (e.g., `2026-02-03T14:30:00Z`) |

### Example Events

**View Event:**
```json
{
  "user_id": 1042,
  "product_id": 5678,
  "event_type": "view",
  "price": 0.0,
  "timestamp": "2026-02-03T14:30:00Z"
}
```

**Cart Event:**
```json
{
  "user_id": 1042,
  "product_id": 5678,
  "event_type": "cart",
  "price": 0.0,
  "timestamp": "2026-02-03T14:31:00Z"
}
```

**Purchase Event:**
```json
{
  "user_id": 1042,
  "product_id": 5678,
  "event_type": "purchase",
  "price": 49.99,
  "timestamp": "2026-02-03T14:32:00Z"
}
```

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+
- Java 11+ (for Spark)
- 8GB+ RAM recommended

### Step 1: Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# Pull and start Ollama (for AI Agent)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull mistral
```

### Step 2: Start Kafka Infrastructure

```bash
# Start Zookeeper, Kafka, and Kafka UI
docker-compose up -d

# Wait for services to be ready (about 30 seconds)
sleep 30

# Create the events topic
docker exec kafka kafka-topics --bootstrap-server localhost:9092 \
  --create --topic ecommerce_events --partitions 3 --replication-factor 1
```

### Step 3: Start Event Generator

```bash
# In a new terminal
python simulator/event_generator.py
```

### Step 4: Run Bronze Layer (Streaming Ingestion)

```bash
# In a new terminal
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,io.delta:delta-spark_2.12:3.1.0 \
  spark/bronze.py
```

### Step 5: Run Silver Layer (Data Cleaning)

```bash
# After Bronze has ingested some data
spark-submit \
  --packages io.delta:delta-spark_2.12:3.1.0 \
  spark/silver.py
```

### Step 6: Run Gold Layer (Business Aggregations)

```bash
spark-submit \
  --packages io.delta:delta-spark_2.12:3.1.0 \
  spark/gold.py
```

### Step 7: Build ML Features

```bash
spark-submit \
  --packages io.delta:delta-spark_2.12:3.1.0 \
  features/build_features.py
```

### Step 8: Train ML Model

```bash
python ml/train_model.py
```

### Step 9: Start AI Agent

```bash
# Ensure Ollama is running: ollama serve
python agent/agent.py
```

### Step 10: Set Up Airflow (Optional)

```bash
# Initialize Airflow
export AIRFLOW_HOME=/opt/airflow
airflow db init
airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

# Copy DAG file
cp airflow/pipeline_dag.py $AIRFLOW_HOME/dags/

# Start Airflow
airflow scheduler &
airflow webserver --port 8081
```

---

## 📁 Project Structure

```
agentic_data_platform/
├── simulator/
│   └── event_generator.py      # Generates streaming e-commerce events
├── spark/
│   ├── bronze.py               # Raw data ingestion layer
│   ├── silver.py               # Cleaned/validated data layer
│   └── gold.py                 # Business aggregates layer
├── features/
│   └── build_features.py       # ML feature engineering
├── ml/
│   └── train_model.py          # Model training pipeline
├── agent/
│   └── agent.py                # LLM-powered SQL agent
├── airflow/
│   └── pipeline_dag.py         # Orchestration DAG
├── docker-compose.yml          # Infrastructure services
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

### Data Directories (Created at Runtime)

```
/data/
├── bronze/
│   └── ecommerce_events/       # Raw Kafka data (Delta)
├── silver/
│   └── ecommerce_events/       # Cleaned data (Delta)
├── gold/
│   ├── revenue_per_hour/       # Revenue aggregations
│   ├── active_users_per_hour/  # User activity metrics
│   └── conversion_rate/        # Funnel metrics
├── features/
│   └── user_features/          # ML features (Delta)
├── models/
│   ├── purchase_predictor.pkl  # Trained model
│   ├── scaler.pkl              # Feature scaler
│   └── metrics.json            # Model performance
└── checkpoints/
    ├── bronze/                 # Bronze streaming checkpoint
    └── silver/                 # Silver streaming checkpoint
```

---

## 🔄 Data Flow

### 1. Data Generation & Ingestion
```
Event Generator → Kafka Topic (ecommerce_events) → Spark Structured Streaming
```

- Events generated at 1/second with realistic distribution (70% views, 20% carts, 10% purchases)
- Kafka provides fault-tolerant message queuing
- Spark consumes in micro-batches

### 2. Medallion Architecture

| Layer | Purpose | Path |
|-------|---------|------|
| **Bronze** | Raw data as-is from Kafka | `/data/bronze/` |
| **Silver** | Cleaned, validated, deduplicated | `/data/silver/` |
| **Gold** | Business aggregations | `/data/gold/` |

### 3. Feature Engineering
```
Silver Data → User-level aggregations → Feature Table → ML Training
```

Features created:
- `purchases_last_24h` - Recent purchase activity
- `avg_order_value` - Average spending
- `events_per_hour` - Engagement frequency
- `view_to_cart_ratio` - Conversion propensity
- `is_purchaser` - Target variable

### 4. ML Pipeline
```
Feature Table → Train/Test Split → StandardScaler → LogisticRegression → Model + Metrics
```

### 5. AI Agent
```
User Question → LangChain Agent → SQL on Gold Tables → LLM Summary → Answer
```

---

## 🤖 AI Agent Usage

The AI agent uses **Ollama with Mistral** to answer natural language questions about your e-commerce data.

### Starting the Agent

```bash
# Ensure Ollama is running
ollama serve &

# Start the agent
python agent/agent.py
```

### Example Questions

```
🤖 Ask a question: What is the total revenue in the last hour?

📊 Answer: The total revenue in the last hour was $3,456.78 from 42 purchases,
with an average order value of $82.30.

🤖 Ask a question: Why did revenue drop in the last hour?

📊 Answer: Revenue dropped by 35% compared to the previous hour. Analysis shows:
- Purchase count decreased from 65 to 42 (-35%)
- Active users remained stable at ~800
- Conversion rate dropped from 12% to 8%
This suggests a potential issue with the checkout process rather than traffic.

🤖 Ask a question: Which users are inactive?

📊 Answer: Based on the user_features table, 2,341 users have not made any
purchase in the last 24 hours despite having previous activity.
Top inactive users by previous engagement: [list of user IDs]
```

### Available Tools

| Tool | Description |
|------|-------------|
| `sql_query` | Execute SQL queries on Gold tables |
| `describe_tables` | Get schema information |
| `table_stats` | Get summary statistics |

### Queryable Tables

- `revenue_per_hour` - Hourly revenue metrics
- `active_users_per_hour` - User activity by hour
- `conversion_rate` - Funnel conversion metrics
- `user_features` - User-level ML features

---

## ⚠️ Failure Handling

### Bronze Layer
- **Kafka disconnection**: Checkpointing ensures no data loss; resumes from last offset
- **Schema changes**: `mergeSchema=true` handles new fields

### Silver Layer
- **Data quality failures**: Pipeline **FAILS** if invalid data detected
- **Validation checks**:
  - NULL user_id → Fail
  - Invalid event_type → Fail
  - Negative prices → Fail
  - Purchase with zero price → Fail

### Gold Layer
- **Empty source data**: Aggregations produce empty tables (not failure)
- **Calculation errors**: Divide-by-zero protected with WHEN clauses

### ML Pipeline
- **Insufficient data**: Skips training if < 100 samples
- **Model validation**: Fails if accuracy < 50%

### Airflow
- **Task retries**: 2-3 retries with 5-minute delay
- **Branching**: ML training can be skipped if insufficient data
- **Trigger rules**: End tasks wait for appropriate completion states

### Recovery Procedures

```bash
# Reset Bronze checkpoint (reprocess all Kafka data)
rm -rf /data/checkpoints/bronze/*

# Reprocess from scratch
# 1. Stop all Spark jobs
# 2. Clear data directories
rm -rf /data/{bronze,silver,gold,features}/*
# 3. Restart pipeline
```

---

## 📈 Scaling Discussion

### Current Limitations (Single Node)

| Component | Limit | Bottleneck |
|-----------|-------|------------|
| Kafka | ~10K msg/sec | Single broker |
| Spark | 2-4 cores | Local mode |
| Delta Lake | ~100GB | Local disk |
| Ollama | 1 request/sec | Single GPU |

### Horizontal Scaling

#### Kafka
```yaml
# Add more brokers to docker-compose.yml
kafka-2:
  image: confluentinc/cp-kafka:7.5.0
  environment:
    KAFKA_BROKER_ID: 2
    # ... same config
```

#### Spark
```bash
# Move to cluster mode
spark-submit --master spark://master:7077 \
  --num-executors 10 \
  --executor-memory 8g \
  spark/bronze.py
```

#### Delta Lake
- Move to distributed storage (HDFS, S3-compatible)
- Enable Delta Lake optimizations:
  ```python
  spark.conf.set("spark.databricks.delta.optimize.maxFileSize", "128mb")
  spark.conf.set("spark.databricks.delta.autoCompact.enabled", "true")
  ```

### Production Recommendations

1. **Kafka**: Deploy 3+ brokers for HA
2. **Spark**: Use Kubernetes or YARN cluster
3. **Storage**: Replace local FS with MinIO (S3-compatible)
4. **Airflow**: Use CeleryExecutor with Redis
5. **LLM**: Deploy multiple Ollama instances behind load balancer
6. **Monitoring**: Add Prometheus + Grafana for metrics

### Expected Scale Targets

| Tier | Events/Day | Storage | Infrastructure |
|------|------------|---------|----------------|
| Dev | 86K | 1GB | Single node |
| Small | 10M | 50GB | 3-node cluster |
| Medium | 100M | 500GB | 10-node cluster |
| Large | 1B+ | 5TB+ | Cloud/K8s |

---

## 📋 Requirements

See `requirements.txt` for Python dependencies.

### System Requirements

- **OS**: Linux (Ubuntu 20.04+ recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Disk**: 20GB+ free space
- **CPU**: 4+ cores recommended
- **GPU**: Optional, improves LLM response time

---

## 🔑 Key Features

✅ **Streaming Data Ingestion** - Real-time Kafka → Spark → Delta Lake  
✅ **Medallion Architecture** - Bronze/Silver/Gold data layers  
✅ **Data Quality** - Validation with fail-fast behavior  
✅ **ML Pipeline** - Feature engineering + model training  
✅ **AI Agent** - Natural language queries on business data  
✅ **Orchestration** - Airflow DAGs for automated scheduling  
✅ **100% Local** - No cloud dependencies  
✅ **100% Open Source** - All tools are free  

---

## 📄 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

