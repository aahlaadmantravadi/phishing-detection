import pickle
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.io import arff

# Ensure we're in the correct directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

def predict_single(website_data, dv, model):
    """
    Makes a prediction for a single website based on its features
    
    Args:
        website_data (dict): Dictionary containing website features
        dv: DictVectorizer object used for feature transformation
        model: Trained model for prediction
        
    Returns:
        float: Probability that the website is legitimate (not phishing)
    """
    X = dv.transform([website_data])
    y_pred = model.predict_proba(X)[:, 1]
    return y_pred[0]

def load_test_sample():
    """
    Loads a sample website from the test dataset for demonstration
    
    Returns:
        dict: Dictionary containing website features
    """
    # Load ARFF file
    data_path = os.path.join(project_dir, 'data', 'dataset.arff')
    data, meta = arff.loadarff(data_path)
    
    # Convert to Pandas DataFrame
    df = pd.DataFrame(data)
    
    # Decode all byte-string columns into int
    for column in df.columns:
        if df[column].dtype == 'object':
            try:
                df[column] = df[column].str.decode('utf-8').astype(int)
            except AttributeError:
                pass
    
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    
    # Split into train/test
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=11)
    
    # Get a sample from test set
    sample_site = df_test.iloc[0].to_dict()
    
    # Remove result if present
    if 'result' in sample_site:
        del sample_site['result']
        
    return sample_site

if __name__ == "__main__":
    # Load model
    model_path = os.path.join(project_dir, 'models', 'phishing_model.bin')
    with open(model_path, 'rb') as f_in:
        dv, model = pickle.load(f_in)
    
    # Get a test website
    site = load_test_sample()
    
    print('Website example:')
    print(site)
    
    # Make prediction
    pred = predict_single(site, dv, model)
    is_phishing = pred < 0.5
    
    print(f'Prediction probability: {pred:.4f}')
    print(f'Website is {"phishing" if is_phishing else "legitimate"}')
    
    # Example of website features
    print("\nExample website features and their meanings:")
    print("1: legitimate feature, 0: suspicious, -1: phishing indicator")
    print("""
    having_ip_address: Does URL contain an IP address instead of domain name
    url_length: Length of the URL (longer URLs more suspicious)
    shortining_service: Does URL use a URL shortening service
    having_at_symbol: Does URL contain @ symbol
    double_slash_redirecting: Does URL have // in unexpected places
    prefix_suffix: Does URL have hyphens in domain name
    having_sub_domain: Number of subdomains (more is suspicious)
    sslfinal_state: Does site use valid SSL certificate
    domain_registeration_length: Duration of domain registration
    favicon: Is favicon loaded from external domain
    port: Are non-standard ports used
    https_token: Does HTTPS appear in domain name
    request_url: Are website resources loaded from external domains
    url_of_anchor: Do anchor links point to different domains
    links_in_tags: Are there external links in tags
    sfh: Do form actions point to external domains
    submitting_to_email: Do forms submit directly to email
    abnormal_url: Does URL match expected domain
    redirect: Multiple redirects (more is suspicious)
    on_mouseover: Does site modify status bar on hover
    rightclick: Is right-click disabled
    popupwidnow: Does site use pop-up windows
    iframe: Does site use iframes
    age_of_domain: How old is the domain
    dnsrecord: Does domain have valid DNS records
    web_traffic: Alexa rank (measure of traffic)
    page_rank: Search engine rank
    google_index: Is site indexed by Google
    links_pointing_to_page: Number of external sites linking to this one
    statistical_report: Is domain in phishing databases
    """)

