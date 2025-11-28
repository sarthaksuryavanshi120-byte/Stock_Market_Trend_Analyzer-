from flask import Flask, render_template, request
import requests, os, io, base64
from dotenv import load_dotenv
from transformers import pipeline
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path)
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
if not NEWSAPI_KEY:
    raise ValueError("NEWSAPI_KEY not set. Check your .env file.")

app = Flask(__name__)

# Initialize models
sentiment_model = pipeline("sentiment-analysis")
summarizer = pipeline("summarization", model="t5-small")

# Predefined companies
COMPANIES = ["TCS", "Infosys", "Reliance", "HDFC Bank", "ICICI Bank"]

# Fetch news
def fetch_news(company):
    if not company:
        return []
    try:
        url = f"https://newsapi.org/v2/everything?q={company}&sortBy=publishedAt&language=en&pageSize=50&apiKey={NEWSAPI_KEY}"
        res = requests.get(url, timeout=10)
        res.raise_for_status()
        return res.json().get("articles", [])
    except Exception as e:
        print("NewsAPI fetch error:", e)
        return []

# Filter news
def filter_news(articles, period):
    now = datetime.utcnow()
    periods = {"1 Month":30, "3 Months":90, "6 Months":180, "1 Year":365}
    delta = timedelta(days=periods.get(period, 30))
    start_date = now - delta
    filtered = []
    for a in articles:
        pub = a.get("publishedAt")
        if not pub: continue
        try:
            pub_dt = datetime.strptime(pub, "%Y-%m-%dT%H:%M:%SZ")
            if pub_dt >= start_date:
                filtered.append(a)
        except:
            continue
    return filtered

# Summarize news
def summarize_news(articles):
    titles = [str(a.get("title", "")) for a in articles if a.get("title")]
    if not titles:
        return "No news available.", []

    # Summarize top 10 titles individually for more relevant summary
    summaries = []
    for t in titles[:10]:
        try:
            s = summarizer(t, max_length=20, min_length=5, do_sample=False)[0]["summary_text"]
            summaries.append(s)
        except:
            summaries.append(t)

    final_summary = " ".join(summaries)
    return final_summary, titles

# Sentiment chart
def sentiment_chart(titles):
    if not titles:
        return None, {"POSITIVE":0,"NEGATIVE":0,"NEUTRAL":0}
    sentiments = {"POSITIVE":0,"NEGATIVE":0,"NEUTRAL":0}
    for t in titles:
        if not t:
            continue
        try:
            res = sentiment_model(str(t))[0]
            label = res.get("label", "NEUTRAL")
            if label not in sentiments:
                sentiments["NEUTRAL"] += 1
            else:
                sentiments[label] += 1
        except:
            sentiments["NEUTRAL"] += 1
    try:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(sentiments.keys(), sentiments.values(), color=["#16a34a","#dc2626","#9ca3af"])
        ax.set_title("Sentiment Distribution")
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Headlines")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        plt.close()
        return base64.b64encode(buf.getvalue()).decode("utf-8"), sentiments
    except:
        return None, sentiments

# Get bullish and bearish headlines
def get_bull_bear(titles):
    bullish = bearish = None
    for t in titles:
        if not t:
            continue
        try:
            label = sentiment_model(str(t))[0].get("label", "NEUTRAL")
            if label == "POSITIVE" and not bullish:
                bullish = t
            if label == "NEGATIVE" and not bearish:
                bearish = t
        except:
            continue
    return bullish, bearish

# Investment advice
def investment_advice(sentiments):
    pos, neg = sentiments.get("POSITIVE",0), sentiments.get("NEGATIVE",0)
    total = pos + neg + sentiments.get("NEUTRAL",0)
    if total == 0:
        return "Not enough data to make a recommendation."
    if pos/total > 0.6:
        return "📈 Based on news sentiment, this stock looks bullish. Investors may consider buying."
    if neg/total > 0.5:
        return "📉 Based on news sentiment, this stock looks bearish. Investors should be cautious."
    return "⚖️ Sentiments are mixed. Investors should do further research before investing."

# Flask route
@app.route("/", methods=["GET","POST"])
def index():
    chart_img = None
    summary = ""
    bullish = bearish = None
    advice = ""
    sentiment_summary = {"POSITIVE":0,"NEGATIVE":0,"NEUTRAL":0}
    result = None
    company = ""

    if request.method == "POST":
        company = (request.form.get("company") or "").strip()
        time_filter = request.form.get("time_filter") or "1 Month"
        trade_type = request.form.get("trade_type") or "Long-Term"

        if not company:
            advice = "⚠️ Please select a company."
        else:
            try:
                articles = fetch_news(company)
                articles = filter_news(articles, time_filter)
                summary, titles = summarize_news(articles[:10])  # only top 10 recent articles
                chart_img, sentiment_summary = sentiment_chart(titles)
                bullish, bearish = get_bull_bear(titles)
                advice = investment_advice(sentiment_summary)
                result = f"Trade Type: {trade_type} | Period: {time_filter}"
            except Exception as e:
                print("Unexpected error:", e)
                advice = "⚠️ Something went wrong while processing the request."

    return render_template(
        "index.html",
        chart_img=chart_img,
        summary=summary,
        bullish=bullish,
        bearish=bearish,
        advice=advice,
        sentiment_summary=sentiment_summary,
        result=result,
        company=company,
        companies=COMPANIES
    )

if __name__ == "__main__":
    app.run(debug=True)
