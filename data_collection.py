import requests
import pandas as pd
import yfinance as yf
import rapidfuzz as rf
from datetime import datetime

from API_KEY import API_KEY
from Reddit_Info import REDDIT_CLIENT_ID, REDDIT_SECRET, USERNAME, PASSWORD

BASE_URL = "https://financialmodelingprep.com/api/v3"

REDDIT_CLIENT_ID = REDDIT_CLIENT_ID
REDDIT_SECRET = REDDIT_SECRET   
USERNAME = USERNAME 
PASSWORD = PASSWORD

def fuzzyMatch(stockName, title):
    return rf.fuzz.partial_token_ratio(stockName.strip().lower(), title.strip().lower()) > 80
    
##### Fetch Reddit posts #####
def fetch_reddit_posts(ticker):
    subreddits = ["stocks", "wallstreetbets", "investing", "stockmarket", "pennystocks", "biotech", "trading", "technicalraptor", "investor", "asktrading", "etoro", "iama", "finance", "stocktrader", "investoradvice"]
    stock = yf.Ticker(ticker)
    stockName = stock.info["longName"].split(",")[0]
    auth = requests.auth.HTTPBasicAuth(REDDIT_CLIENT_ID, REDDIT_SECRET)
    data = {"grant_type": "password", "username": USERNAME, "password": PASSWORD}
    headers = {"User-Agent": "tradingAITraining"}
    res = requests.post("https://www.reddit.com/api/v1/access_token", auth=auth, data=data, headers=headers)
    token = res.json()["access_token"]
    headers.update({"Authorization": f"bearer {token}"})

    redditPosts = []
    for subreddit in subreddits:
        url = f"https://oauth.reddit.com/r/{subreddit}/top?t=month&limit=100" # Fetch top posts of the month
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            for post in response.json()["data"]["children"]:
                redditPosts.append({
                    "timestamp": pd.to_datetime(datetime.fromtimestamp(post["data"]["created_utc"]), utc=True),
                    "title": post["data"]["title"],
                })
        else:
            print(f"Error fetching {subreddit}: {response.status_code} - {response.json()}")
    tickerPosts = [post for post in redditPosts if fuzzyMatch(ticker,post["title"]) or fuzzyMatch(stockName,post["title"])]
    return tickerPosts


def get_reddit_sentiment(symbol, days=30):
    try:
        # Fetch relevant Reddit posts
        reddit_posts = fetch_reddit_posts(symbol)
        
        if not reddit_posts:
            print(f"No Reddit posts found for {symbol}")
            return {
                "postCount": 0,
                "recentPostCount": 0
            }
        
        # Calculate total number of posts
        total_posts = len(reddit_posts)
        
        # Calculate recent posts (last 30 days by default)
        cutoff_date = pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=days)
        recent_posts = [post for post in reddit_posts if post["timestamp"] >= cutoff_date]
        recent_post_count = len(recent_posts)
        
        return {
            "postCount": total_posts,
            "recentPostCount": recent_post_count
        }
        
    except Exception as e:
        print(f"Error getting Reddit sentiment for {symbol}: {e}")
        return {
            "postCount": 0,
            "recentPostCount": 0
        }
    
def get_reddit_post_count(symbol, days=365):
    try:
        # Fetch relevant Reddit posts
        reddit_posts = fetch_reddit_posts(symbol)
        
        if not reddit_posts:
            return 0
        
        # Calculate posts from the last year
        cutoff_date = pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=days)
        recent_posts = [post for post in reddit_posts if post["timestamp"] >= cutoff_date]
        return len(recent_posts)
        
    except Exception as e:
        print(f"Error getting Reddit post count for {symbol}: {e}")
        return 0


##### Get P/E ratio #####
def get_pe_ratio(symbol):
    try:
        stock = yf.Ticker(symbol)
        return stock.info.get("trailingPE")
        if pe_ratio:
            return pe_ratio
        
        url = f"{BASE_URL}/ratios/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("peRatio")
    except Exception as e:
        print(f"Error fetching P/E ratio for {symbol}: {e}")
    return None


##### Get PEG ratio #####
def get_peg_ratio(symbol):
    url = f"{BASE_URL}/ratios/{symbol}?apikey={API_KEY}&limit=1"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()[0]["priceEarningsToGrowthRatio"]
    return None


##### Get Current ratio #####
def get_current_ratio(symbol):
    try:
        url = f"{BASE_URL}/ratios/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("currentRatio")
        
        url = f"{BASE_URL}/balance-sheet-statement/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            data = response.json()[0]
            current_assets = data.get("totalCurrentAssets")
            current_liabilities = data.get("totalCurrentLiabilities")
            if current_assets and current_liabilities != 0:
                return round(current_assets / current_liabilities, 2)
    except Exception as e:
        print(f"Error fetching current ratio for {symbol}: {e}")
    return None


##### Get ROE (Return on Equity) #####
def get_roe(symbol):
    try:
        url = f"{BASE_URL}/ratios/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("returnOnEquity")
    except Exception as e:
        print(f"Error fetching ROE for {symbol}: {e}")
    return None


##### Get ROA (Return on Assets) #####
def get_roa(symbol):
    try:
        url = f"{BASE_URL}/ratios/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("returnOnAssets")
    except Exception as e:
        print(f"Error fetching ROA for {symbol}: {e}")
    return None


##### Get ROI (Return on Investment) #####
def get_roi(symbol):
    try:
        url = f"{BASE_URL}/ratios/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("returnOnCapitalEmployed")
        
        url_income = f"{BASE_URL}/income-statement/{symbol}?limit=1&apikey={API_KEY}"
        url_balance = f"{BASE_URL}/balance-sheet-statement/{symbol}?limit=1&apikey={API_KEY}"

        response_income = requests.get(url_income)
        response_balance = requests.get(url_balance)

        if response_income.status_code == 200 and response_balance.status_code == 200:
            net_income = response_income.json()[0].get("netIncome")
            total_investment = response_balance.json()[0].get("totalAssets")
            if net_income and total_investment != 0:
                return round(net_income / total_investment, 4)
    except Exception as e:
        print(f"Error fetching ROI for {symbol}: {e}")
    return None


##### Get EPS (Earnings per Share) #####
def get_eps(symbol):
    try:
        stock = yf.Ticker(symbol)
        eps = stock.info.get("trailingEps")
        if eps:
            return eps
        
        url = f"{BASE_URL}/income-statement/{symbol}?limit=1&apikey={API_KEY}"
        response = requests.get(url)
        if response.status_code == 200 and response.json():
            return response.json()[0].get("eps")
    except Exception as e:
        print(f"Error fetching EPS for {symbol}: {e}")
    return None


##### Get market cap of a stock #####
def get_market_cap(symbol):
    url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()[0]["mktCap"]
    return None

##### Get market cap vs sector size #####
def get_market_cap_relative_to_sector(symbol):
    try:
        # Step 1: Get the company's profile to obtain sector and market cap
        profile_url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
        profile_resp = requests.get(profile_url)
        if profile_resp.status_code != 200:
            print(f"Error fetching profile for {symbol}: {profile_resp.status_code}")
            return None
            
        profile_data = profile_resp.json()
        if not profile_data:
            print(f"No profile data for {symbol}")
            return None
            
        company_sector = profile_data[0].get("sector")
        company_market_cap = profile_data[0].get("mktCap")
        
        if not company_sector or not company_market_cap:
            print(f"Missing sector or market cap data for {symbol}")
            return None
            
        print(f"Company: {symbol}, Sector: {company_sector}, Market Cap: {company_market_cap}")
        
        # Step 2: Get all companies in the same sector
        sector_url = f"{BASE_URL}/stock-screener?sector={company_sector}&apikey={API_KEY}"
        sector_resp = requests.get(sector_url)
        if sector_resp.status_code != 200:
            print(f"Error fetching sector companies: {sector_resp.status_code}")
            return None
            
        sector_companies = sector_resp.json()
        if not sector_companies:
            print(f"No companies found in sector: {company_sector}")
            return None
            
        # Step 3: Calculate total sector market cap
        sector_market_caps = []
        for company in sector_companies:
            if company.get("marketCap"):
                sector_market_caps.append(company["marketCap"])
        
        if not sector_market_caps:
            print(f"No market cap data available for companies in {company_sector} sector")
            return None
            
        total_sector_market_cap = sum(sector_market_caps)
        
        # Step 4: Calculate the relative size
        relative_size = company_market_cap / total_sector_market_cap
        
        # Step 5: Calculate company's rank in the sector by market cap
        sector_companies.sort(key=lambda x: x.get("marketCap", 0), reverse=True)
        company_rank = 1
        for i, company in enumerate(sector_companies):
            if company["symbol"] == symbol:
                company_rank = i + 1
                break
                
        result = {
            "symbol": symbol,
            "sector": company_sector,
            "companyMarketCap": company_market_cap,
            "totalSectorMarketCap": total_sector_market_cap,
            "relativeSize": relative_size,  # As a decimal (0.xx)
            "percentOfSector": relative_size * 100,  # As a percentage
            "rankInSector": company_rank,
            "totalCompaniesInSector": len(sector_companies)
        }
        
        return relative_size  # Return just the relative size as a decimal
        
    except Exception as e:
        print(f"Error calculating market cap relative to sector for {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return None


##### Sector and Industry Classification #####
def get_sector_industry(symbol):
    url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()[0]
        return {"sector": data["sector"], "industry": data["industry"]}
    return None


##### Trading Volume #####
def get_average_volume(symbol):
    url = f"{BASE_URL}/historical-price-full/{symbol}?apikey={API_KEY}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json().get("historical", [])
        volumes = [item["volume"] for item in data[:30]]
        return {"averageVolume": sum(volumes) / len(volumes)}
    return None


##### Trading Volume RELATIVE to Sector #####
def get_average_volume_relative_to_sector(symbol):
    try:
        # Step 1: Get the company's sector
        profile_url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
        profile_resp = requests.get(profile_url)
        if profile_resp.status_code != 200:
            print(f"Error fetching profile for {symbol}: {profile_resp.status_code}")
            return None
            
        profile_data = profile_resp.json()
        if not profile_data:
            print(f"No profile data for {symbol}")
            return None
            
        sector = profile_data[0].get("sector")
        if not sector:
            print(f"No sector information for {symbol}")
            return None
            
        print(f"Sector for {symbol}: {sector}")
        
        # Step 2: Get a list of companies in the same sector
        sector_url = f"{BASE_URL}/stock-screener?sector={sector}&apikey={API_KEY}"
        sector_resp = requests.get(sector_url)
        if sector_resp.status_code != 200:
            print(f"Error fetching sector companies: {sector_resp.status_code}")
            return None
            
        sector_companies = sector_resp.json()
        if not sector_companies:
            print(f"No companies found in sector: {sector}")
            return None
            
        # Limit to a reasonable number of companies (top by market cap)
        sector_companies.sort(key=lambda x: x.get("marketCap", 0), reverse=True)
        sector_companies = sector_companies[:50]  # Take top 50 companies by market cap
        sector_symbols = [company["symbol"] for company in sector_companies]
        
        print(f"Found {len(sector_symbols)} companies in {sector} sector")
        
        # Step 3: Calculate average volume for target stock (last 30 days)
        stock_volume = get_average_volume(symbol)
        if not stock_volume:
            print(f"Could not get volume for {symbol}")
            return None
            
        target_avg_volume = stock_volume["averageVolume"]
        
        # Step 4: Calculate average volume for sector stocks (last 30 days)
        sector_volumes = []
        for sector_symbol in sector_symbols:
            # Skip the target stock (we'll add it separately)
            if sector_symbol == symbol:
                continue
                
            # Get volume for this sector stock
            vol_data = get_average_volume(sector_symbol)
            if vol_data:
                sector_volumes.append(vol_data["averageVolume"])
        
        if not sector_volumes:
            print(f"Could not get volume data for any stocks in {sector} sector")
            return None
            
        sector_avg_volume = sum(sector_volumes) / len(sector_volumes)
        
        # Step 5: Calculate the ratio
        volume_ratio = target_avg_volume / sector_avg_volume
        
        result = {
            "stockSymbol": symbol,
            "sector": sector,
            "stockAverageVolume": target_avg_volume,
            "sectorAverageVolume": sector_avg_volume,
            "volumeRatio": volume_ratio  # > 1 means higher than sector average
        }
        
        return volume_ratio  # Just return the ratio as requested
        
    except Exception as e:
        print(f"Error calculating relative volume for {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return None


##### BETA vs SECTOR BETA #####
def get_beta_vs_sector(symbol):
    # Step 1: Retrieve the company's profile to get its beta and sector.
    profile_url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
    profile_resp = requests.get(profile_url)
    if profile_resp.status_code != 200:
        return None
    profile_data = profile_resp.json()
    if not profile_data:
        return None
    # Extract the sector and beta for the given symbol
    sector = profile_data[0].get("sector")
    stock_beta = profile_data[0].get("beta")
    if sector is None or stock_beta is None:
        return None

    # Step 2: Retrieve companies within the same sector.
    screener_url = f"{BASE_URL}/stock-screener?sector={sector}&apikey={API_KEY}"
    screener_resp = requests.get(screener_url)
    if screener_resp.status_code != 200:
        return None
    sector_data = screener_resp.json()
    if not sector_data:
        return None

    # Step 3: Compute the average beta for the sector.
    total_beta = 0
    count = 0
    for company in sector_data:
        company_beta = company.get("beta")
        if company_beta is not None:
            total_beta += company_beta
            count += 1

    if count == 0:
        return None

    avg_beta = total_beta / count

    # Step 4: Calculate the relative beta, for example, as a ratio.
    relative_beta = stock_beta / avg_beta
    return relative_beta



def get_market_cap_change(symbol):
    try:
        # Step 1: Get current market cap from the profile endpoint
        profile_url = f"{BASE_URL}/profile/{symbol}?apikey={API_KEY}"
        profile_resp = requests.get(profile_url)
        if profile_resp.status_code != 200:
            print(f"Error fetching profile for {symbol}: {profile_resp.status_code}")
            return None
        profile_data = profile_resp.json()
        if not profile_data:
            print(f"No profile data for {symbol}")
            return None
        current_market_cap = profile_data[0].get("mktCap")
        if current_market_cap is None:
            print(f"Current market cap not available for {symbol}")
            return None

        # Step 2: Get historical market cap data from FMP
        historical_url = f"{BASE_URL}/historical-market-capitalization/{symbol}?limit=2000&apikey={API_KEY}"
        historical_resp = requests.get(historical_url)
        if historical_resp.status_code != 200:
            print(f"Error fetching historical market cap for {symbol}: {historical_resp.status_code}")
            return None
            
        historical_data = historical_resp.json()
        
        # Print response to debug
        print(f"Historical data type: {type(historical_data)}")
        if isinstance(historical_data, dict):
            print(f"Historical data keys: {historical_data.keys()}")
        elif isinstance(historical_data, list) and len(historical_data) > 0:
            print(f"Sample record: {historical_data[0]}")
        else:
            print(f"Historical data is empty or in unexpected format")
            
        # Handle different possible response formats
        if isinstance(historical_data, dict):
            historical_data = historical_data.get("historical", [])
        
        if not historical_data:
            # Try alternative endpoint
            alt_url = f"{BASE_URL}/historical-price-full/{symbol}?apikey={API_KEY}"
            alt_resp = requests.get(alt_url)
            if alt_resp.status_code == 200:
                alt_data = alt_resp.json()
                if isinstance(alt_data, dict) and "historical" in alt_data:
                    historical_data = alt_data["historical"]
                    print(f"Using alternative historical data source")
            
            if not historical_data:
                print(f"No historical market cap data for {symbol}")
                return None

        # Step 3: Determine target date (3 years ago)
        target_date = datetime.now() - pd.DateOffset(years=3)
        print(f"Target date: {target_date}")
        
        # Sort historical data by date
        try:
            historical_data.sort(key=lambda x: pd.to_datetime(x.get("date", "0000-00-00")), reverse=True)
        except Exception as e:
            print(f"Error sorting data: {e}")
            # Try a simpler approach
            historical_data.sort(key=lambda x: str(x.get("date", "")), reverse=True)
        
        # Find the oldest record
        if historical_data:
            oldest_date = pd.to_datetime(historical_data[-1]["date"])
            print(f"Oldest available date: {oldest_date}")
        
        # Find the record where the date is closest to 3 years ago
        historical_market_cap = None
        closest_date = None
        closest_date_diff = float('inf')
        
        for record in historical_data:
            try:
                record_date = pd.to_datetime(record["date"])
                date_diff = abs((record_date - target_date).days)
                
                # Check if this record is closer to our target date
                if date_diff < closest_date_diff:
                    closest_date_diff = date_diff
                    closest_date = record_date
                    
                    # Use marketCap if available, otherwise calculate from price and shares
                    if "marketCap" in record:
                        historical_market_cap = record["marketCap"]
                    elif "close" in record and "volume" in record:
                        # This is a rough approximation, not ideal
                        historical_market_cap = record["close"] * record["volume"]
                    
                # If we found a date before our target and it's within 60 days, that's good enough
                if record_date <= target_date and date_diff < 60:
                    break
                    
            except (ValueError, KeyError) as e:
                print(f"Error processing record: {e}")
                continue

        if historical_market_cap is None:
            print(f"No suitable historical market cap found for {symbol}")
            if closest_date:
                print(f"Closest available date was: {closest_date}")
            return None

        # Step 4: Calculate the decimal change
        decimal_change = (current_market_cap - historical_market_cap) / historical_market_cap
        print(f"Current market cap: {current_market_cap}")
        print(f"Historical market cap ({closest_date}): {historical_market_cap}")
        print(f"Decimal change: {decimal_change}")

        return decimal_change
        
    except Exception as e:
        print(f"Error calculating market cap change for {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return None


##### Get all features #####
def get_all_features(symbol):
    return {
        "Market Cap": get_market_cap(symbol),
        "Market Cap vs Sector Size": get_market_cap_relative_to_sector(symbol),
        "Change in Market Cap (3Y)": get_market_cap_change(symbol),
        "PE Ratio": get_pe_ratio(symbol),
        "PEG Ratio": get_peg_ratio(symbol),
        "Average Trading Volume": get_average_volume(symbol),
        "Trading Volume vs Sector": get_average_volume_relative_to_sector(symbol),
        "Current Ratio": get_current_ratio(symbol),
        "ROE": get_roe(symbol),
        "ROA": get_roa(symbol),
        "ROI": get_roi(symbol),
        "EPS": get_eps(symbol),
        "Beta vs Sector": get_beta_vs_sector(symbol),
        "Reddit Posts (1Y)": get_reddit_post_count(symbol, days=365),
        "Sector & Industry": get_sector_industry(symbol),
    }



#### Extract individual features ####
def extract_individual_features(symbol):
    features = get_all_features(symbol)
    for key, value in features.items():
        print(key, ":", value)
    

##### Save features to CSV #####
def features_to_csv():
    symbols = ["GOOGL", "T", "CHTR", "EA", "META", "NFLX", "VZ", "WBD", 
               "ABNB", "AMZN", "CMG", "DHI", "F", "HD", "LULU", "MCD", "NKE", "TSLA", 
               "KO", "COST", "GIS", "PEP", "PG", "WBA", "WMT",
               "CVX", "COP", "XOM", "VLO",
               "ALL", "AXP", "BAC", "BLK", "CB", "GS", "JPM", "PYPL", "V", 
               "AMGN", "CI", "CVS", "HUM", "ISRG", "JNJ", "LLY", "MRNA", "PFE",
               "BA", "DAL", "FDX", "HON", "LMT", "UBER", "WM",
               "ACN", "AMD", "AAPL", "AVGO", "CSCO", "IBM", "INTC", "MU", "MSFT", "NVDA", "ORCL", "PLTR", "QCOM", "CRM", "NOW",
               "AMCR", "DD", "FMC", "PPG", "SHW",
               "CBRE", "EQIX", "O",
               "AEP", "D", "VST", "XEL"]  
    data = []

    for symbol in symbols:
        features = get_all_features(symbol)
        features["Symbol"] = symbol
        data.append(features)

    df = pd.DataFrame(data)
    df.to_csv("stock_features.csv", index=False)
    
    

def main():    
    # print(extract_individual_features("TSLA"))
    print(features_to_csv())
    #print(fetch_reddit_posts("TSLA"))
    
    
if __name__ == "__main__":
    main()