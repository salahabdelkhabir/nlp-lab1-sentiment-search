"""Generate realistic sample datasets for development/testing."""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


REVIEW_TEMPLATES = {
    "positive": [
        "This product is amazing I love it",
        "Great quality and fast shipping would buy again",
        "Perfect exactly what I needed for my kitchen",
        "Excellent value for the price highly recommended",
        "Very satisfied with my purchase works great",
        "Best thing I have bought in a long time",
        "Wonderful product exceeded my expectations",
        "Fantastic quality and great customer service",
        "I am very happy with this purchase",
        "Outstanding product worth every penny",
        "This is the best coffee maker I have ever owned",
        "The quality is superb and it arrived quickly",
        "I use this every single day and love it",
        "Perfect gift for anyone who loves cooking",
        "So glad I bought this highly recommend to everyone",
    ],
    "neutral": [
        "It is okay does the job but nothing special",
        "Not bad but not great either it works",
        "Works fine for the price you pay",
        "Average quality nothing special about it",
        "Decent product could be better for the price",
        "It works as expected no complaints really",
        "Middle of the road product does what it says",
        "Good enough for what I need it for",
        "Not terrible but I have seen better options",
        "Fine I guess it does what it says it does",
    ],
    "negative": [
        "Terrible product broke after one single use",
        "Worst purchase I have ever made on this site",
        "Complete waste of money do not buy this",
        "Very poor quality very disappointed with it",
        "Does not work as advertised at all",
        "I hate this product it is completely useless",
        "Awful experience will return it immediately",
        "Cheap material fell apart in just one week",
        "Do not waste your money on this garbage",
        "Horrible product regret buying it so much",
    ],
}

TWEET_TEMPLATES = {
    "positive": [
        "I love this so much it is amazing",
        "Having a great day everything is wonderful",
        "Just got the best news ever so happy right now",
        "This is fantastic I could not ask for more",
        "So excited about this wonderful development",
        "Feeling great today life is beautiful and fun",
        "Absolutely love everything about this place",
        "What a wonderful experience really enjoyed it",
        "So happy right now this is perfect for me",
        "Best decision I ever made truly amazing stuff",
        "omg this is the best thing ever lol",
        "so happy rn can't believe this is real",
        "just amazinggggg love it so much",
        "finally something that works perfectly",
        "yessss this is what I have been waiting for",
    ],
    "negative": [
        "I hate this so much it is terrible",
        "Having a awful day everything is going wrong",
        "Just got the worst news ever so sad and upset",
        "This is horrible I could not be more disappointed",
        "So disappointed about this terrible situation",
        "Feeling awful today life is just horrible",
        "Absolutely hate everything about this dumb thing",
        "What a terrible experience really hated every bit",
        "So sad right now this is the worst ever",
        "Worst decision I ever made truly awful experience",
        "this is so bad I can't even deal with it",
        "worst day ever everything is going wrong ugh",
        "so annoyed right now this is ridiculous",
        "I can't believe how bad this is seriously",
        "omg this sucks so much I hate it here",
    ],
}


def make_amazon_sample(n=5000):
    data = []
    for i in range(n):
        score = np.random.choice([1, 2, 3, 4, 5], p=[0.08, 0.07, 0.15, 0.35, 0.35])
        if score <= 2:
            template = np.random.choice(REVIEW_TEMPLATES["negative"])
        elif score == 3:
            template = np.random.choice(REVIEW_TEMPLATES["neutral"])
        else:
            template = np.random.choice(REVIEW_TEMPLATES["positive"])

        # Add noise: mix sentiment words between classes
        if np.random.random() < 0.15:
            noise = np.random.choice(["good", "bad", "okay", "nice", "terrible", "fine"])
            template = template.replace(np.random.choice(template.split()), noise)
        if np.random.random() < 0.3:
            template += " " + np.random.choice([
                "would recommend", "five stars", "three stars",
                "two thumbs up", "not my favorite",
            ])

        data.append({
            "Id": i + 1,
            "ProductId": f"B00{i:06d}",
            "UserId": f"A{np.random.randint(1000000, 9999999)}",
            "ProfileName": f"User{i}",
            "HelpfulnessNumerator": np.random.randint(0, 10),
            "HelpfulnessDenominator": np.random.randint(1, 15),
            "Score": score,
            "Time": np.random.randint(1_300_000_000, 1_400_000_000),
            "Summary": template.split()[0],
            "Text": template,
        })
    df = pd.DataFrame(data)
    df.to_csv(RAW_DIR / "amazon_reviews.csv", index=False)
    print(f"Created {n} sample Amazon reviews")
    return df


def make_sentiment140_sample(n=5000):
    data = []
    for i in range(n):
        sentiment = np.random.choice([0, 4], p=[0.5, 0.5])
        template = np.random.choice(
            TWEET_TEMPLATES["positive"] if sentiment == 4 else TWEET_TEMPLATES["negative"]
        )
        # Add noise: flip some sentiment words
        if np.random.random() < 0.1:
            noise = np.random.choice(["love", "hate", "good", "bad", "great", "awful"])
            words = template.split()
            if len(words) > 3:
                words[np.random.randint(1, len(words)-1)] = noise
                template = " ".join(words)
        # Add noise: mentions, hashtags
        if np.random.random() < 0.3:
            template = f"@{np.random.choice(['user1','user2','friend','mom'])} {template}"
        if np.random.random() < 0.2:
            template += f" #{np.random.choice(['love','fail','win','life','sad'])}"

        data.append({
            "sentiment": sentiment,
            "id": i + 1,
            "date": "May 23 2026",
            "query": "NO_QUERY",
            "user": f"user{i}",
            "text": template,
        })
    df = pd.DataFrame(data)
    df.to_csv(RAW_DIR / "sentiment140.csv", index=False, header=False)
    print(f"Created {n} sample Sentiment140 tweets")
    return df


if __name__ == "__main__":
    make_amazon_sample(5_000)
    make_sentiment140_sample(5_000)
    print("\nSample data created.")
