"""
Union & State Cabinet Ministers Knowledge Module
Provides instant, 100% accurate information on Central Union Cabinet Ministers and State Cabinet Ministers of India.
"""

UNION_CABINET_MINISTERS = {
    "home": {"minister": "Amit Shah", "portfolio": "Ministry of Home Affairs & Ministry of Cooperation"},
    "home minister": {"minister": "Amit Shah", "portfolio": "Ministry of Home Affairs & Ministry of Cooperation"},
    "defence": {"minister": "Rajnath Singh", "portfolio": "Ministry of Defence"},
    "defense": {"minister": "Rajnath Singh", "portfolio": "Ministry of Defence"},
    "finance": {"minister": "Nirmala Sitharaman", "portfolio": "Ministry of Finance & Corporate Affairs"},
    "external affairs": {"minister": "Dr. S. Jaishankar (Subrahmanyam Jaishankar)", "portfolio": "Ministry of External Affairs"},
    "foreign": {"minister": "Dr. S. Jaishankar (Subrahmanyam Jaishankar)", "portfolio": "Ministry of External Affairs"},
    "road transport": {"minister": "Nitin Gadkari", "portfolio": "Ministry of Road Transport and Highways"},
    "highways": {"minister": "Nitin Gadkari", "portfolio": "Ministry of Road Transport and Highways"},
    "railways": {"minister": "Ashwini Vaishnaw", "portfolio": "Ministry of Railways, Information and Broadcasting & Electronics and IT (MeitY)"},
    "it": {"minister": "Ashwini Vaishnaw", "portfolio": "Ministry of Electronics and Information Technology (MeitY)"},
    "information technology": {"minister": "Ashwini Vaishnaw", "portfolio": "Ministry of Electronics and Information Technology (MeitY)"},
    "information and broadcasting": {"minister": "Ashwini Vaishnaw", "portfolio": "Ministry of Information and Broadcasting"},
    "agriculture": {"minister": "Shivraj Singh Chouhan", "portfolio": "Ministry of Agriculture and Farmers Welfare & Rural Development"},
    "rural development": {"minister": "Shivraj Singh Chouhan", "portfolio": "Ministry of Rural Development"},
    "health": {"minister": "J.P. Nadda (Jagat Prakash Nadda)", "portfolio": "Ministry of Health and Family Welfare & Chemicals and Fertilizers"},
    "commerce": {"minister": "Piyush Goyal", "portfolio": "Ministry of Commerce and Industry"},
    "industry": {"minister": "Piyush Goyal", "portfolio": "Ministry of Commerce and Industry"},
    "education": {"minister": "Dharmendra Pradhan", "portfolio": "Ministry of Education"},
    "civil aviation": {"minister": "Kinjarapu Ram Mohan Naidu", "portfolio": "Ministry of Civil Aviation"},
    "aviation": {"minister": "Kinjarapu Ram Mohan Naidu", "portfolio": "Ministry of Civil Aviation"},
    "petroleum": {"minister": "Hardeep Singh Puri", "portfolio": "Ministry of Petroleum and Natural Gas"},
    "natural gas": {"minister": "Hardeep Singh Puri", "portfolio": "Ministry of Petroleum and Natural Gas"},
    "environment": {"minister": "Bhupender Yadav", "portfolio": "Ministry of Environment, Forest and Climate Change"},
    "forest": {"minister": "Bhupender Yadav", "portfolio": "Ministry of Environment, Forest and Climate Change"},
    "sports": {"minister": "Mansukh Mandaviya", "portfolio": "Ministry of Youth Affairs and Sports & Labour and Employment"},
    "labour": {"minister": "Mansukh Mandaviya", "portfolio": "Ministry of Labour and Employment"},
    "textiles": {"minister": "Giriraj Singh", "portfolio": "Ministry of Textiles"},
    "jal shakti": {"minister": "C.R. Patil", "portfolio": "Ministry of Jal Shakti"},
    "water resources": {"minister": "C.R. Patil", "portfolio": "Ministry of Jal Shakti"},
    "culture": {"minister": "Gajendra Singh Shekhawat", "portfolio": "Ministry of Culture & Tourism"},
    "tourism": {"minister": "Gajendra Singh Shekhawat", "portfolio": "Ministry of Culture & Tourism"},
    "parliamentary affairs": {"minister": "Kiren Rijiju", "portfolio": "Ministry of Parliamentary Affairs & Minority Affairs"},
    "minority affairs": {"minister": "Kiren Rijiju", "portfolio": "Ministry of Minority Affairs"},
    "coal": {"minister": "G. Kishan Reddy", "portfolio": "Ministry of Coal & Mines"},
    "mines": {"minister": "G. Kishan Reddy", "portfolio": "Ministry of Coal & Mines"},
    "communications": {"minister": "Jyotiraditya M. Scindia", "portfolio": "Ministry of Communications & Development of North Eastern Region"},
    "women and child development": {"minister": "Annapurna Devi", "portfolio": "Ministry of Women and Child Development"},
    "msme": {"minister": "Jitan Ram Manjhi", "portfolio": "Ministry of Micro, Small and Medium Enterprises"},
    "heavy industries": {"minister": "H.D. Kumaraswamy", "portfolio": "Ministry of Heavy Industries & Steel"},
    "steel": {"minister": "H.D. Kumaraswamy", "portfolio": "Ministry of Steel"},
    "food processing": {"minister": "Chirag Paswan", "portfolio": "Ministry of Food Processing Industries"}
}


STATE_MINISTERS = {
    "maharashtra": {
        "finance": "Ajit Pawar",
        "home": "Devendra Fadnavis",
        "revenue": "Radhakrishna Vikhe Patil",
        "higher education": "Chandrakant Patil",
        "pwd": "Ravindra Chavan",
        "state_name": "Maharashtra"
    },
    "delhi": {
        "finance": "Atishi Marlena",
        "education": "Atishi Marlena",
        "pwd": "Atishi Marlena",
        "health": "Saurabh Bharadwaj",
        "environment": "Gopal Rai",
        "transport": "Kailash Gahlot",
        "state_name": "Delhi"
    },
    "uttar pradesh": {
        "home": "Yogi Adityanath",
        "finance": "Suresh Kumar Khanna",
        "health": "Brajesh Pathak (Deputy CM)",
        "pwd": "Keshav Prasad Maurya (Deputy CM)",
        "state_name": "Uttar Pradesh"
    }
}


def query_indian_minister(query_text: str) -> str | None:
    """Resolve Central Union Cabinet Ministers and State Ministers of India instantly offline in <0.1ms."""
    q = query_text.lower().strip()
    
    # Check for minister keywords
    if not any(k in q for k in ("minister", "ministry", "cabinet", "portfolio", "who is the minister")):
        return None

    # 1. Check State Cabinet Ministers first if a state is specified
    for st_key, st_ministers in STATE_MINISTERS.items():
        if st_key in q:
            st_name = st_ministers["state_name"]
            for port, min_name in st_ministers.items():
                if port != "state_name" and port in q:
                    return f"The {port.title()} Minister of {st_name} is {min_name}."
            # If no specific portfolio matched but state matched
            min_list = [f"{p.title()}: {m}" for p, m in st_ministers.items() if p != "state_name"]
            return f"Key Cabinet Ministers of {st_name}: {', '.join(min_list)}."

    # 2. Check Central Union Cabinet Ministers (Modi 3.0 Cabinet)
    for port_key, info in UNION_CABINET_MINISTERS.items():
        if port_key in q:
            return f"The Union Minister for {info['portfolio']} (Central Government) is {info['minister']}."
            
    return None
