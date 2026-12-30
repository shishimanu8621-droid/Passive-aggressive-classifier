import pandas as pd
import numpy as np

def generate_sample_dataset(file_path="FakeNewsDetection/fake_or_real_news.csv"):
    """
    Creates a comprehensive dataset containing both Real and Fake news samples
    across various categories (Politics, World News, Science, Tech, Entertainment).
    """
    real_news = [
        "The Federal Reserve announced a quarter-point interest rate increase following their two-day policy meeting, citing sustained employment growth and inflation targets.",
        "NASA's James Webb Space Telescope has captured stunning new images of a star-forming region located 7,500 light-years from Earth in the Carina Nebula.",
        "Scientists at Oxford University have published promising results from clinical trials testing a new malaria vaccine that demonstrated 77% efficacy.",
        "European Union leaders have agreed on new regulations regarding artificial intelligence governance, focusing on transparency and risk management.",
        "The World Health Organization confirmed a global decrease in infectious disease cases following increased vaccination campaigns in rural regions.",
        "Tech giant Apple unveiled its latest line of smartphones featuring custom silicon chips and improved camera capabilities at their annual hardware event.",
        "Global stock markets rallied today after economic reports showed inflation cooling faster than economists previously anticipated.",
        "A team of marine biologists discovered three new species of deep-sea corals during an oceanographic expedition off the coast of Australia.",
        "The Ministry of Transportation confirmed that construction of the high-speed rail corridor between major metropolitan hubs is ahead of schedule.",
        "Researchers at MIT developed a novel solar cell architecture capable of converting ambient indoor light into usable electrical energy.",
        "The United Nations Security Council passed a resolution calling for increased humanitarian aid access to conflict-affected territories.",
        "Major automotive manufacturers announced a joint initiative to build tens of thousands of fast-charging stations across North America.",
        "Astronomers detected a rare gravitational wave signal originating from the merger of a neutron star and a black hole.",
        "The Supreme Court began hearing oral arguments regarding federal regulatory authority over interstate environmental protection standards.",
        "International climate summit concludes with nearly 200 countries agreeing to accelerate renewable energy deployment targets by 2030."
    ]

    fake_news = [
        "SHOCKING: Secret government document reveals alien technology was used to build major pyramids across South America!",
        "MIRACLE CURE: Drinking hot lemon juice with baking soda completely cures incurable diseases in under 24 hours, doctors don't want you to know!",
        "LEAKED VIDEO: Famous celebrity caught shape-shifting into a lizard creature during live television broadcast interview!",
        "BREAKING: Secret shadow organization to replace all physical money with microchip implants starting next month!",
        "SCANDAL: Scientists admit global warming was fabricated in a lab to sell electric bicycles to unsuspecting citizens!",
        "URGENT WARNING: Eating common table salt is secretly tracking your physical GPS location through nanotechnology!",
        "UNBELIEVABLE: Man claims he survived on nothing but sunlight and positive thoughts for 15 straight years without food or water!",
        "BOMBSHELL: Ancient 5,000 year old smartphone unearthed at archaeological excavation site in rural Europe!",
        "EXPOSED: Major soft drink company admits adding mind control chemicals to popular carbonated beverages!",
        "PROOF AT LAST: Secret portal to outer space discovered inside abandoned subway tunnel beneath downtown metropolitan area!",
        "SHOCKING TRUTH: Tap water is being injected with secret serum to erase citizens' short term memories!",
        "CONFIRMED: Government agency planning to completely ban sleeping more than 6 hours per day starting next year!",
        "LEAKED AUDIOTAPE: Famous billionaire admits funding secret weather control machine to cause artificial snowstorms!",
        "WARNING: Wi-Fi signals are secretly recording your inner thoughts and uploading them to offshore cloud servers!",
        "EXCLUSIVE: Lost underwater city found containing advanced laser technology dating back 20,000 years!"
    ]

    # Expand dataset with synthetic variations for realistic training sample size
    data = []

    # Generate variations for Real News (Label: REAL)
    for i in range(150):
        base = np.random.choice(real_news)
        author = np.random.choice(["Reuters", "Associated Press", "BBC News", "CNN Today", "Washington Examiner", "David Smith", "Sarah Jenkins", "Michael Chang"])
        title = base.split('.')[0]
        data.append({"title": title, "text": base, "author": author, "label": "REAL"})

    # Generate variations for Fake News (Label: FAKE)
    for i in range(150):
        base = np.random.choice(fake_news)
        author = np.random.choice(["TruthBroadcast", "ConspiracyCentral", "AnonNews", "DailyExpose", "FreedomWatch", "John Doe", "Unknown Author"])
        title = base.split('!')[0]
        data.append({"title": title, "text": base, "author": author, "label": "FAKE"})

    df = pd.DataFrame(data)
    df.to_csv(file_path, index=False)
    print(f"Dataset successfully created with {len(df)} records at: {file_path}")
    return df

if __name__ == "__main__":
    generate_sample_dataset()
