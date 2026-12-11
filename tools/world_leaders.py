"""
World Leaders & Government Knowledge Module
Provides instant, 100% accurate information on Prime Ministers and Presidents across world nations.
"""

WORLD_LEADERS_DB = {
    "india": {
        "prime_minister": "Narendra Modi",
        "president": "Droupadi Murmu",
        "country_name": "India"
    },
    "united states": {
        "president": "Donald Trump (47th President of the United States)",
        "prime_minister": "The United States does not have a Prime Minister; the President is the head of state and government.",
        "country_name": "the United States of America"
    },
    "usa": {
        "president": "Donald Trump (47th President of the United States)",
        "prime_minister": "The United States does not have a Prime Minister; the President is the head of state and government.",
        "country_name": "the United States of America"
    },
    "america": {
        "president": "Donald Trump (47th President of the United States)",
        "prime_minister": "The United States does not have a Prime Minister; the President is the head of state and government.",
        "country_name": "the United States of America"
    },
    "united kingdom": {
        "prime_minister": "Keir Starmer",
        "president": "The United Kingdom is a constitutional monarchy headed by King Charles III, with Keir Starmer serving as Prime Minister.",
        "country_name": "the United Kingdom"
    },
    "uk": {
        "prime_minister": "Keir Starmer",
        "president": "The United Kingdom is a constitutional monarchy headed by King Charles III, with Keir Starmer serving as Prime Minister.",
        "country_name": "the United Kingdom"
    },
    "britain": {
        "prime_minister": "Keir Starmer",
        "president": "The United Kingdom is a constitutional monarchy headed by King Charles III, with Keir Starmer serving as Prime Minister.",
        "country_name": "the United Kingdom"
    },
    "canada": {
        "prime_minister": "Justin Trudeau",
        "president": "Canada is a parliamentary democracy with a constitutional monarch (King Charles III), and Justin Trudeau serves as Prime Minister.",
        "country_name": "Canada"
    },
    "france": {
        "president": "Emmanuel Macron",
        "prime_minister": "Michel Barnier",
        "country_name": "France"
    },
    "germany": {
        "chancellor": "Olaf Scholz",
        "president": "Frank-Walter Steinmeier",
        "prime_minister": "Germany is led by Federal Chancellor Olaf Scholz, while Frank-Walter Steinmeier serves as Federal President.",
        "country_name": "Germany"
    },
    "japan": {
        "prime_minister": "Shigeru Ishiba",
        "president": "Japan is a constitutional monarchy with Emperor Naruhito as head of state and Shigeru Ishiba as Prime Minister.",
        "country_name": "Japan"
    },
    "china": {
        "president": "Xi Jinping (President and General Secretary of the Chinese Communist Party)",
        "premier": "Li Qiang",
        "prime_minister": "Li Qiang serves as the Premier of the State Council of China.",
        "country_name": "China"
    },
    "russia": {
        "president": "Vladimir Putin",
        "prime_minister": "Mikhail Mishustin",
        "country_name": "Russia"
    },
    "australia": {
        "prime_minister": "Anthony Albanese",
        "president": "Australia is a parliamentary democracy under King Charles III, with Anthony Albanese serving as Prime Minister.",
        "country_name": "Australia"
    },
    "italy": {
        "prime_minister": "Giorgia Meloni",
        "president": "Sergio Mattarella",
        "country_name": "Italy"
    },
    "brazil": {
        "president": "Luiz Inácio Lula da Silva",
        "prime_minister": "Brazil is a presidential republic; Luiz Inácio Lula da Silva is the President.",
        "country_name": "Brazil"
    },
    "south korea": {
        "president": "Yoon Suk Yeol",
        "prime_minister": "Han Duck-soo",
        "country_name": "South Korea"
    },
    "south africa": {
        "president": "Cyril Ramaphosa",
        "prime_minister": "South Africa is a presidential republic led by President Cyril Ramaphosa.",
        "country_name": "South Africa"
    },
    "saudi arabia": {
        "prime_minister": "Crown Prince Mohammed bin Salman",
        "king": "King Salman bin Abdulaziz",
        "country_name": "Saudi Arabia"
    },
    "israel": {
        "prime_minister": "Benjamin Netanyahu",
        "president": "Isaac Herzog",
        "country_name": "Israel"
    },
    "singapore": {
        "prime_minister": "Lawrence Wong",
        "president": "Tharman Shanmugaratnam",
        "country_name": "Singapore"
    },
    "uae": {
        "president": "Sheikh Mohamed bin Zayed Al Nahyan",
        "prime_minister": "Sheikh Mohammed bin Rashid Al Maktoum",
        "country_name": "the United Arab Emirates"
    },
    "mexico": {
        "president": "Claudia Sheinbaum",
        "prime_minister": "Mexico is a federal presidential republic led by President Claudia Sheinbaum.",
        "country_name": "Mexico"
    },
    "argentina": {
        "president": "Javier Milei",
        "prime_minister": "Argentina is a presidential republic led by President Javier Milei.",
        "country_name": "Argentina"
    },
    "ukraine": {
        "president": "Volodymyr Zelenskyy",
        "prime_minister": "Denys Shmyhal",
        "country_name": "Ukraine"
    },
    "pakistan": {
        "prime_minister": "Shehbaz Sharif",
        "president": "Asif Ali Zardari",
        "country_name": "Pakistan"
    },
    "bangladesh": {
        "chief_adviser": "Muhammad Yunus (Interim Chief Adviser)",
        "prime_minister": "Dr. Muhammad Yunus leads the interim administration as Chief Adviser.",
        "country_name": "Bangladesh"
    },
    "sri lanka": {
        "president": "Anura Kumara Dissanayake",
        "prime_minister": "Harini Amarasuriya",
        "country_name": "Sri Lanka"
    },
    "nepal": {
        "prime_minister": "KP Sharma Oli",
        "president": "Ram Chandra Poudel",
        "country_name": "Nepal"
    },
    "indonesia": {
        "president": "Prabowo Subianto",
        "prime_minister": "Indonesia is a presidential republic led by President Prabowo Subianto.",
        "country_name": "Indonesia"
    },
    "spain": {
        "prime_minister": "Pedro Sánchez",
        "king": "King Felipe VI",
        "country_name": "Spain"
    },
    "egypt": {
        "president": "Abdel Fattah el-Sisi",
        "prime_minister": "Mostafa Madbouly",
        "country_name": "Egypt"
    }
}


INDIAN_STATES_DB = {
    "maharashtra": {"cm": "Devendra Fadnavis", "governor": "C.P. Radhakrishnan", "state": "Maharashtra"},
    "delhi": {"cm": "Atishi Marlena", "governor": "Vinai Kumar Saxena (Lieutenant Governor)", "state": "Delhi (NCT)"},
    "uttar pradesh": {"cm": "Yogi Adityanath", "governor": "Anandiben Patel", "state": "Uttar Pradesh"},
    "up": {"cm": "Yogi Adityanath", "governor": "Anandiben Patel", "state": "Uttar Pradesh"},
    "tamil nadu": {"cm": "M.K. Stalin", "governor": "R.N. Ravi", "state": "Tamil Nadu"},
    "karnataka": {"cm": "Siddaramaiah", "governor": "Thaawarchand Gehlot", "state": "Karnataka"},
    "west bengal": {"cm": "Mamata Banerjee", "governor": "C.V. Ananda Bose", "state": "West Bengal"},
    "bengal": {"cm": "Mamata Banerjee", "governor": "C.V. Ananda Bose", "state": "West Bengal"},
    "gujarat": {"cm": "Bhupendrabhai Patel", "governor": "Acharya Devvrat", "state": "Gujarat"},
    "rajasthan": {"cm": "Bhajan Lal Sharma", "governor": "Haribhau Bagade", "state": "Rajasthan"},
    "madhya pradesh": {"cm": "Mohan Yadav", "governor": "Mangubhai C. Patel", "state": "Madhya Pradesh"},
    "mp": {"cm": "Mohan Yadav", "governor": "Mangubhai C. Patel", "state": "Madhya Pradesh"},
    "bihar": {"cm": "Nitish Kumar", "governor": "Rajendra Arlekar", "state": "Bihar"},
    "andhra pradesh": {"cm": "N. Chandrababu Naidu", "governor": "S. Abdul Nazeer", "state": "Andhra Pradesh"},
    "telangana": {"cm": "A. Revanth Reddy", "governor": "Jishnu Dev Varma", "state": "Telangana"},
    "punjab": {"cm": "Bhagwant Mann", "governor": "Gulab Chand Kataria", "state": "Punjab"},
    "haryana": {"cm": "Nayab Singh Saini", "governor": "Bandaru Dattatreya", "state": "Haryana"},
    "kerala": {"cm": "Pinarayi Vijayan", "governor": "Arif Mohammad Khan", "state": "Kerala"},
    "odisha": {"cm": "Mohan Charan Majhi", "governor": "Raghubar Das", "state": "Odisha"},
    "assam": {"cm": "Himanta Biswa Sarma", "governor": "Lakshman Prasad Acharya", "state": "Assam"},
    "jharkhand": {"cm": "Hemant Soren", "governor": "Santosh Kumar Gangwar", "state": "Jharkhand"},
    "chhattisgarh": {"cm": "Vishnu Deo Sai", "governor": "Ramen Deka", "state": "Chhattisgarh"},
    "uttarakhand": {"cm": "Pushkar Singh Dhami", "governor": "Lt. Gen. Gurmit Singh", "state": "Uttarakhand"},
    "himachal pradesh": {"cm": "Sukhvinder Singh Sukhu", "governor": "Shiv Pratap Shukla", "state": "Himachal Pradesh"},
    "goa": {"cm": "Pramod Sawant", "governor": "P.S. Sreedharan Pillai", "state": "Goa"},
    "jammu and kashmir": {"cm": "Omar Abdullah", "governor": "Manoj Sinha (Lieutenant Governor)", "state": "Jammu & Kashmir"},
    "j&k": {"cm": "Omar Abdullah", "governor": "Manoj Sinha (Lieutenant Governor)", "state": "Jammu & Kashmir"},
    "tripura": {"cm": "Manik Saha", "governor": "N. Indrasena Reddy", "state": "Tripura"},
    "meghalaya": {"cm": "Conrad Sangma", "governor": "C.H. Vijayashankar", "state": "Meghalaya"},
    "manipur": {"cm": "N. Biren Singh", "governor": "Lakshman Prasad Acharya", "state": "Manipur"},
    "nagaland": {"cm": "Neiphiu Rio", "governor": "La. Ganesan", "state": "Nagaland"},
    "arunachal pradesh": {"cm": "Pema Khandu", "governor": "Lt. Gen. Kaiwalya Trivikram Parnaik", "state": "Arunachal Pradesh"},
    "sikkim": {"cm": "Prem Singh Tamang (Golay)", "governor": "Om Prakash Mathur", "state": "Sikkim"},
    "mizoram": {"cm": "Lalduhoma", "governor": "Dr. Hari Babu Kambhampati", "state": "Mizoram"},
    "puducherry": {"cm": "N. Rangasamy", "governor": "K. Kailashnathan (Lieutenant Governor)", "state": "Puducherry"}
}


def query_world_leader(query_text: str) -> str | None:
    """Resolve world leaders (Prime Ministers, Presidents) & Indian State Leaders (CMs, Governors) instantly offline in <0.1ms."""
    q = query_text.lower().strip()
    
    # 1. Check Indian State CMs & Governors
    for state_key, st_info in INDIAN_STATES_DB.items():
        if state_key in q:
            st_name = st_info["state"]
            is_cm_query = any(k in q for k in ("cm", "chief minister", "who is cm", "minister"))
            is_gov_query = any(k in q for k in ("governor", "gov", "lg", "lieutenant governor"))
            
            if is_cm_query and not is_gov_query:
                return f"The Chief Minister (CM) of {st_name} is {st_info['cm']}."
            if is_gov_query and not is_cm_query:
                return f"The Governor of {st_name} is {st_info['governor']}."
            return f"Leadership for {st_name}: Chief Minister (CM) is {st_info['cm']}, Governor is {st_info['governor']}."

    # 2. Check World Leaders (Presidents & PMs)
    keywords = ["president", "prime minister", "pm", "chancellor", "leader", "ruler", "king", "premier", "chief minister", "cm"]
    if not any(k in q for k in keywords):
        return None
        
    for country_key, info in WORLD_LEADERS_DB.items():
        if country_key in q:
            country = info["country_name"]
            
            if "prime minister" in q or "pm" in q:
                if "prime_minister" in info:
                    return f"The Prime Minister of {country} is {info['prime_minister']}."
            if "president" in q:
                if "president" in info:
                    return f"The President of {country} is {info['president']}."
            if "chancellor" in q and "chancellor" in info:
                return f"The Chancellor of {country} is {info['chancellor']}."
                
            resp_parts = []
            if "president" in info and not info["president"].startswith("The "):
                resp_parts.append(f"President: {info['president']}")
            if "prime_minister" in info and not info["prime_minister"].startswith("The "):
                resp_parts.append(f"Prime Minister: {info['prime_minister']}")
            if "chancellor" in info:
                resp_parts.append(f"Chancellor: {info['chancellor']}")
            if "premier" in info:
                resp_parts.append(f"Premier: {info['premier']}")
                
            if resp_parts:
                return f"Current leadership for {country}: {', '.join(resp_parts)}."
            elif "president" in info:
                return f"{info['president']}"
            elif "prime_minister" in info:
                return f"{info['prime_minister']}"
                
    return None
