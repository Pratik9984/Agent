import sqlite3
import os
import sys

DB_PATH = os.path.join(os.getcwd(), "agent_history.db")

def generate_and_insert():
    print("=== Generating Huge Dataset ===")
    
    # 1. Setup SQLite database
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS learned_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phrase TEXT UNIQUE,
            response TEXT
        )
    """)
    
    # Clear existing learned responses to start with clean generated dataset
    cursor.execute("DELETE FROM learned_responses")
    
    # 2. Define base data patterns
    data_pairs = []
    
    # Category A: Conversational & Identity
    greetings = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "namaste", "yo", "wassup"]
    for g in greetings:
        data_pairs.append((g, "Hello! How can I assist you today?"))
        data_pairs.append((f"{g} baburao", "Hello! How can I assist you today?"))
        
    identities = [
        ("what is your name", "My name is Baburao, your offline desktop AI assistant."),
        ("tell me your name", "My name is Baburao, your offline desktop AI assistant."),
        ("who are you", "My name is Baburao, your offline desktop AI assistant."),
        ("who is baburao", "Baburao is your offline desktop AI assistant, created by Pratik."),
        ("who i am", "You are Pratik, my creator and user!"),
        ("what is my name", "You are Pratik!"),
        ("who is your creator", "I was built and created by Pratik."),
        ("who created you", "I was built and created by Pratik."),
        ("who made you", "I was built and created by Pratik."),
        ("tell me about yourself", "I am Baburao, an offline desktop assistant. I can open apps, control volume, play YouTube songs, click text on screen, and manage windows."),
        ("what can you do", "I can launch applications, play videos/songs, control system volume/brightness, take screenshots, move cursor, and close active windows."),
        # Antigravity and Gemini identity queries
        ("what is antigravity", "Antigravity is Google DeepMind's agentic AI coding assistant designed to pair program with you."),
        ("who is antigravity", "I am Antigravity, a powerful agentic AI coding assistant designed by Google DeepMind."),
        ("who are you antigravity", "I am Antigravity, a powerful agentic AI coding assistant designed by Google DeepMind."),
        ("who created antigravity", "Antigravity was designed and created by the Google DeepMind team."),
        ("who built antigravity", "Antigravity was designed and created by the Google DeepMind team."),
        ("what is gemini", "Gemini is Google's state-of-the-art family of multimodal AI models."),
        ("who is gemini", "Gemini is Google's state-of-the-art family of multimodal AI models."),
        ("tell me about gemini", "Gemini is Google's state-of-the-art family of multimodal AI models."),
        ("switch to gemini model", "Model provider switched to Google AI Studio. I am now hot-swapped to Gemini."),
        ("enable gemini", "Model provider switched to Google AI Studio. I am now hot-swapped to Gemini.")
    ]
    data_pairs.extend(identities)
    
    # Category B: System Volume Controls (10 levels, increase, decrease, mute)
    volume_keywords = ["volume", "sound", "master volume"]
    for kw in volume_keywords:
        for lvl in range(0, 101, 10):
            data_pairs.append((f"set {kw} to {lvl}", f"Successfully set volume to {lvl}%."))
            data_pairs.append((f"change {kw} to {lvl}", f"Successfully set volume to {lvl}%."))
            data_pairs.append((f"set {kw} level to {lvl}", f"Successfully set volume to {lvl}%."))
            data_pairs.append((f"{kw} to {lvl}", f"Successfully set volume to {lvl}%."))
            data_pairs.append((f"{kw} level {lvl}", f"Successfully set volume to {lvl}%."))
            
        data_pairs.append((f"mute {kw}", "Successfully set volume to 0%."))
        data_pairs.append((f"mute", "Successfully set volume to 0%."))
        data_pairs.append((f"silent", "Successfully set volume to 0%."))
        data_pairs.append((f"unmute", "Successfully set volume to 50%."))
        data_pairs.append((f"turn off {kw}", "Successfully set volume to 0%."))
        
        # Increase/Decrease steps
        for up in ["volume up", "increase volume", "raise volume", "higher volume", "make it louder"]:
            data_pairs.append((up, "Volume increased by 10%."))
        for down in ["volume down", "reduce volume", "lower volume", "decrease volume", "lower the volume"]:
            data_pairs.append((down, "Volume decreased by 10%."))

    # Category C: Display Brightness Controls (10 levels, increase, decrease)
    brightness_keywords = ["brightness", "screen brightness", "display brightness", "screen light"]
    for kw in brightness_keywords:
        for lvl in range(10, 101, 10):
            data_pairs.append((f"set {kw} to {lvl}", f"Successfully set screen brightness to {lvl}%."))
            data_pairs.append((f"change {kw} to {lvl}", f"Successfully set screen brightness to {lvl}%."))
            data_pairs.append((f"{kw} to {lvl}", f"Successfully set screen brightness to {lvl}%."))
            data_pairs.append((f"{kw} level {lvl}", f"Successfully set screen brightness to {lvl}%."))
            
        for up in ["brightness up", "increase brightness", "make screen brighter", "raise brightness"]:
            data_pairs.append((up, "Screen brightness increased by 10%."))
        for down in ["brightness down", "reduce brightness", "make screen darker", "lower brightness"]:
            data_pairs.append((down, "Screen brightness decreased by 10%."))

    # Category D: Application Openers (Brave, Chrome, Notepad, File Explorer, VSCode)
    apps = [
        ("brave", "Brave Browser"),
        ("brave browser", "Brave Browser"),
        ("chrome", "Google Chrome"),
        ("google chrome", "Google Chrome"),
        ("notepad", "Notepad"),
        ("calculator", "Calculator"),
        ("calc", "Calculator"),
        ("paint", "Paint"),
        ("mspaint", "Paint"),
        ("settings", "Settings"),
        ("windows settings", "Settings"),
        ("file explorer", "File Explorer"),
        ("explorer", "File Explorer"),
        ("file manager", "File Explorer"),
        ("task manager", "Task Manager"),
        ("cmd", "Command Prompt"),
        ("command prompt", "Command Prompt"),
        ("powershell", "PowerShell"),
        ("youtube", "YouTube"),
        ("google", "Google"),
        ("github", "GitHub")
    ]
    for app_ph, app_name in apps:
        data_pairs.append((f"open {app_ph}", f"I have opened {app_name}."))
        data_pairs.append((f"start {app_ph}", f"I have opened {app_name}."))
        data_pairs.append((f"launch {app_ph}", f"I have opened {app_name}."))
        data_pairs.append((f"run {app_ph}", f"I have opened {app_name}."))
        data_pairs.append((f"play {app_ph}", f"I have opened {app_name}."))
        
    # Category E: YouTube Search & Playback variations
    songs = [
        "marathi song", "marathi songs", "hindi song", "punjabi song", "english song", 
        "coding music", "lofi beats", "study music", "relaxing music", "romantic songs", 
        "rock music", "pop music", "jazz beats", "guitar instrumental", "devotional song"
    ]
    for song in songs:
        data_pairs.append((f"play {song}", f"I have opened YouTube and am playing the first result for: {song}."))
        data_pairs.append((f"play {song} on youtube", f"I have opened YouTube and am playing the first result for: {song}."))
        data_pairs.append((f"open youtube and play {song}", f"I have opened YouTube and am playing the first result for: {song}."))
        data_pairs.append((f"open youtube play {song}", f"I have opened YouTube and am playing the first result for: {song}."))
        data_pairs.append((f"search {song} on youtube", f"I have opened YouTube and searched for your query: {song}."))
        data_pairs.append((f"search for {song} on youtube", f"I have opened YouTube and searched for your query: {song}."))

    # Category F: Media Control Shortcuts
    data_pairs.extend([
        ("change the songs", "I have sent the media control command: shift+n."),
        ("next song", "I have sent the media control command: shift+n."),
        ("next video", "I have sent the media control command: shift+n."),
        ("play next", "I have sent the media control command: shift+n."),
        ("skip song", "I have sent the media control command: shift+n."),
        ("previous song", "I have sent the media control command: shift+p."),
        ("play previous song", "I have sent the media control command: shift+p."),
        ("prev song", "I have sent the media control command: shift+p."),
        ("pause song", "I have sent the media control command: k."),
        ("pause music", "I have sent the media control command: k."),
        ("stop music", "I have sent the media control command: k."),
        ("resume song", "I have sent the media control command: k."),
        ("resume music", "I have sent the media control command: k."),
        ("stop this", "I have sent the media control command: k."),
        ("pause", "I have sent the media control command: k.")
    ])

    # Category G: Window Close & List Management
    close_keywords = [
        "close window", "close active window", "close folder", "close the folder", 
        "close file explorer", "close file manager", "close brave", "close chrome"
    ]
    for kw in close_keywords:
        data_pairs.append((kw, "I have closed the active window."))
        
    window_lists = ["list open windows", "show open windows", "list windows", "show windows", "list active windows"]
    for kw in window_lists:
        data_pairs.append((kw, "Here are all open windows currently running on the screen."))

    # Category H: Visual Navigation Actions (Clicks and hovers)
    actions = ["click", "press", "tap", "click on", "press on", "click the"]
    targets = ["first song", "first video", "login button", "submit", "search bar", "close", "next", "play", "pause", "home"]
    for act in actions:
        for tgt in targets:
            data_pairs.append((f"{act} {tgt}", f"Successfully clicked target '{tgt}' at coordinates."))
            
    hovers = ["hover on", "hover over", "move cursor to", "move mouse to"]
    for h in hovers:
        for tgt in targets:
            data_pairs.append((f"{h} {tgt}", f"Successfully moved cursor to target '{tgt}' coordinates."))

    # Category I: Provider Settings Hot-swap switches
    data_pairs.extend([
        ("switch provider to gemini", "Model provider switched to Google AI Studio. I am now hot-swapped to Gemini."),
        ("switch to gemini", "Model provider switched to Google AI Studio. I am now hot-swapped to Gemini."),
        ("switch to google", "Model provider switched to Google AI Studio. I am now hot-swapped to Gemini."),
        ("switch provider to groq", "Model provider switched to Groq. I am now hot-swapped to Groq."),
        ("switch to groq", "Model provider switched to Groq. I am now hot-swapped to Groq."),
        ("switch to ollama", "Model provider switched to local Ollama. I am now hot-swapped to Llama."),
        ("switch provider to ollama", "Model provider switched to local Ollama. I am now hot-swapped to Llama."),
        ("switch to local brain", "Model provider switched to local self-trained brain. I will now run 100% locally on your neural network model."),
        ("switch to my model", "Model provider switched to local self-trained brain. I will now run 100% locally on your neural network model."),
        ("train local brain", "Local neural brain training completed successfully! I am now running on your self-trained model."),
        ("train my brain", "Local neural brain training completed successfully! I am now running on your self-trained model."),
        ("enable deep learning", "Model provider switched to local self-trained brain. I will now run 100% locally on your neural network model."),
        ("switch to deep learning", "Model provider switched to local self-trained brain. I will now run 100% locally on your neural network model.")
    ])

    # Category J: Siri/Bixby Phone & Email Actions
    data_pairs.extend([
        ("send mail", "I have opened your mail client to compose the email."),
        ("send email", "I have opened your mail client to compose the email."),
        ("send email to test@gmail.com with subject hello and body check", "I have opened your mail client to compose the email. Destination: test@gmail.com."),
        ("send mail to pratik@gmail.com subject test body check", "I have opened your mail client to compose the email. Destination: pratik@gmail.com."),
        ("make a call", "I have opened the Skype call interface."),
        ("call pratik", "I have initiated a Skype call for: pratik."),
        ("call contact", "I have opened the Skype call interface."),
        ("call 1234567890", "I have launched the phone dialer for the number: 1234567890."),
        ("call 9876543210", "I have launched the phone dialer for the number: 9876543210.")
    ])

    # Category K: System Feature Toggles
    features = ["wifi", "wi-fi", "bluetooth", "airplane mode", "airplane", "battery saver", "power saver", "eye protection", "night light", "night shield"]
    for feat in features:
        for turn in ["on", "enable", "start", "turn on"]:
            data_pairs.append((f"{turn} {feat}", f"I have turned {feat} on."))
        for turn in ["off", "disable", "stop", "turn off"]:
            data_pairs.append((f"{turn} {feat}", f"I have turned {feat} off."))

    # Category L: General Coding & Software Engineering Knowledge
    coding_qa = [
        ("what is python", "Python is a high-level, interpreted programming language known for readability and clean syntax."),
        ("what is javascript", "JavaScript is a lightweight, dynamic programming language used for web applications and server-side development."),
        ("what is c++", "C++ is a high-performance compiled language used for system programming, game engines, and low-level development."),
        ("what is git", "Git is a distributed version control system for tracking changes in source code during software development."),
        ("how to commit in git", "Use 'git add .' followed by 'git commit -m \"your message\"' and 'git push'."),
        ("what is rest api", "A REST API is an architectural style for providing standards between computer systems on the web using HTTP methods."),
        ("what is recursion", "Recursion is a programming method where a function calls itself to solve smaller instances of a problem."),
        ("what is object oriented programming", "OOP is a paradigm based on concepts of objects containing data (fields) and code (methods)."),
        ("what is virtual environment in python", "A virtual environment in Python isolates project dependencies independently from system packages."),
        ("what is pip", "Pip is the standard package installer for Python libraries from the Python Package Index (PyPI)."),
        ("what is docker", "Docker is a platform for containerizing applications to run consistently across environments."),
        ("what is big o notation", "Big O notation measures the theoretical time and memory complexity of algorithms as input size grows."),
        ("what is json", "JSON (JavaScript Object Notation) is a lightweight text format for data exchange."),
        ("what is html", "HTML (HyperText Markup Language) is the standard markup language for creating web page structures."),
        ("what is css", "CSS (Cascading Style Sheets) is used for styling and designing HTML web interfaces."),
        ("what is sql", "SQL (Structured Query Language) is the standard language for querying and managing relational databases."),
        ("what is async await", "Async/await allows writing non-blocking asynchronous code in a readable synchronous structure.")
    ]
    data_pairs.extend(coding_qa)

    # Category M: Pratik's Personal Profile & Identity
    pratik_profile = [
        ("what is my full name", "Your full name is Pratik Umesh Shinde, but I call you Pratik!"),
        ("what is my name", "Your name is Pratik Umesh Shinde!"),
        ("who am i", "You are Pratik Umesh Shinde, a final year Information Technology student and developer!"),
        ("what is my father's name", "Your father's name is Umesh Shinde."),
        ("what is my father name", "Your father's name is Umesh Shinde."),
        ("who is my father", "Your father is Umesh Shinde."),
        ("what is my mother's name", "Your mother's name is Vijaya Shinde."),
        ("what is my mother name", "Your mother's name is Vijaya Shinde."),
        ("who is my mother", "Your mother is Vijaya Shinde."),
        ("what is my home town", "Your hometown is Borgaon, Karmala."),
        ("where is my hometown", "Your hometown is Borgaon, Karmala."),
        ("where do i live", "You are currently living in Manjari Bk, Pune."),
        ("what is my current location", "You are currently living in Manjari Bk, Pune."),
        ("where am i living", "You are currently living in Manjari Bk, Pune."),
        ("what college do i go to", "You are studying at Pune District Education Association's College of Engineering (PDEA COEM), Manjari, Pune."),
        ("where do i study", "You study Information Technology at PDEA College of Engineering, Manjari, Pune."),
        ("what is my college", "Your college is Pune District Education Association's College of Engineering, Manjari, Pune."),
        ("what is my branch", "You are in the Information Technology (IT) department."),
        ("what is my year", "You are in your Final (Last) Year of Information Technology."),
        ("what bike do i have", "You have a Pulsar 125 bike!"),
        ("what is my bike", "You have a Pulsar 125 bike!"),
        ("what phone do i have", "You have a Samsung Galaxy S24 FE phone!"),
        ("what is my phone", "You have a Samsung Galaxy S24 FE phone!"),
        ("what are my hobbies", "Your hobbies are coding, building new projects, and playing cricket!"),
        ("what do i love", "You love coding, building new projects, and playing cricket!"),
        ("what is my phone number", "Your phone number is 8421526195."),
        ("what is my mobile number", "Your phone number is 8421526195."),
        ("what is my email", "Your primary email is pratikshinde909090@gmail.com and secondary email is pratikshinde0165@gmail.com."),
        ("what is my primary email", "Your primary email is pratikshinde909090@gmail.com."),
        ("what is my secondary email", "Your secondary email is pratikshinde0165@gmail.com.")
    ]
    data_pairs.extend(pratik_profile)

    # Category N: World Leaders (Prime Ministers & Presidents)
    world_leaders_pairs = [
        ("who is prime minister of india", "The Prime Minister of India is Narendra Modi."),
        ("who is pm of india", "The Prime Minister of India is Narendra Modi."),
        ("who is president of india", "The President of India is Droupadi Murmu."),
        ("who is president of america", "The President of the United States of America is Donald Trump."),
        ("who is president of usa", "The President of the United States of America is Donald Trump."),
        ("who is president of united states", "The President of the United States of America is Donald Trump."),
        ("who is prime minister of uk", "The Prime Minister of the United Kingdom is Keir Starmer."),
        ("who is prime minister of britain", "The Prime Minister of the United Kingdom is Keir Starmer."),
        ("who is prime minister of canada", "The Prime Minister of Canada is Justin Trudeau."),
        ("who is president of france", "The President of France is Emmanuel Macron."),
        ("who is chancellor of germany", "The Chancellor of Germany is Olaf Scholz."),
        ("who is prime minister of japan", "The Prime Minister of Japan is Shigeru Ishiba."),
        ("who is president of china", "The President of China is Xi Jinping."),
        ("who is president of russia", "The President of Russia is Vladimir Putin."),
        ("who is prime minister of australia", "The Prime Minister of Australia is Anthony Albanese."),
        ("who is prime minister of italy", "The Prime Minister of Italy is Giorgia Meloni."),
        ("who is president of brazil", "The President of Brazil is Luiz Inácio Lula da Silva."),
        ("who is president of south korea", "The President of South Korea is Yoon Suk Yeol."),
        ("who is prime minister of israel", "The Prime Minister of Israel is Benjamin Netanyahu."),
        ("who is prime minister of singapore", "The Prime Minister of Singapore is Lawrence Wong."),
        ("who is president of uae", "The President of the United Arab Emirates is Sheikh Mohamed bin Zayed Al Nahyan."),
        ("who is president of mexico", "The President of Mexico is Claudia Sheinbaum."),
        ("who is president of argentina", "The President of Argentina is Javier Milei."),
        ("who is president of ukraine", "The President of Ukraine is Volodymyr Zelenskyy."),
        ("who is prime minister of pakistan", "The Prime Minister of Pakistan is Shehbaz Sharif."),
        ("who is leader of bangladesh", "The interim Chief Adviser of Bangladesh is Muhammad Yunus.")
    ]
    data_pairs.extend(world_leaders_pairs)

    # Category O: Indian State Chief Ministers (CMs) & Governors
    cm_gov_pairs = [
        ("who is cm of maharashtra", "The Chief Minister of Maharashtra is Devendra Fadnavis."),
        ("who is chief minister of maharashtra", "The Chief Minister of Maharashtra is Devendra Fadnavis."),
        ("who is governor of maharashtra", "The Governor of Maharashtra is C.P. Radhakrishnan."),
        ("who is cm of delhi", "The Chief Minister of Delhi is Atishi Marlena."),
        ("who is chief minister of delhi", "The Chief Minister of Delhi is Atishi Marlena."),
        ("who is governor of delhi", "The Lieutenant Governor of Delhi is Vinai Kumar Saxena."),
        ("who is cm of uttar pradesh", "The Chief Minister of Uttar Pradesh is Yogi Adityanath."),
        ("who is cm of up", "The Chief Minister of Uttar Pradesh is Yogi Adityanath."),
        ("who is governor of uttar pradesh", "The Governor of Uttar Pradesh is Anandiben Patel."),
        ("who is cm of tamil nadu", "The Chief Minister of Tamil Nadu is M.K. Stalin."),
        ("who is governor of tamil nadu", "The Governor of Tamil Nadu is R.N. Ravi."),
        ("who is cm of karnataka", "The Chief Minister of Karnataka is Siddaramaiah."),
        ("who is governor of karnataka", "The Governor of Karnataka is Thaawarchand Gehlot."),
        ("who is cm of west bengal", "The Chief Minister of West Bengal is Mamata Banerjee."),
        ("who is governor of west bengal", "The Governor of West Bengal is C.V. Ananda Bose."),
        ("who is cm of gujarat", "The Chief Minister of Gujarat is Bhupendrabhai Patel."),
        ("who is governor of gujarat", "The Governor of Gujarat is Acharya Devvrat."),
        ("who is cm of rajasthan", "The Chief Minister of Rajasthan is Bhajan Lal Sharma."),
        ("who is governor of rajasthan", "The Governor of Rajasthan is Haribhau Bagade."),
        ("who is cm of madhya pradesh", "The Chief Minister of Madhya Pradesh is Mohan Yadav."),
        ("who is governor of madhya pradesh", "The Governor of Madhya Pradesh is Mangubhai C. Patel."),
        ("who is cm of bihar", "The Chief Minister of Bihar is Nitish Kumar."),
        ("who is governor of bihar", "The Governor of Bihar is Rajendra Arlekar."),
        ("who is cm of andhra pradesh", "The Chief Minister of Andhra Pradesh is N. Chandrababu Naidu."),
        ("who is governor of andhra pradesh", "The Governor of Andhra Pradesh is S. Abdul Nazeer."),
        ("who is cm of telangana", "The Chief Minister of Telangana is A. Revanth Reddy."),
        ("who is governor of telangana", "The Governor of Telangana is Jishnu Dev Varma."),
        ("who is cm of punjab", "The Chief Minister of Punjab is Bhagwant Mann."),
        ("who is governor of punjab", "The Governor of Punjab is Gulab Chand Kataria."),
        ("who is cm of haryana", "The Chief Minister of Haryana is Nayab Singh Saini."),
        ("who is governor of haryana", "The Governor of Haryana is Bandaru Dattatreya."),
        ("who is cm of kerala", "The Chief Minister of Kerala is Pinarayi Vijayan."),
        ("who is governor of kerala", "The Governor of Kerala is Arif Mohammad Khan."),
        ("who is cm of odisha", "The Chief Minister of Odisha is Mohan Charan Majhi."),
        ("who is governor of odisha", "The Governor of Odisha is Raghubar Das."),
        ("who is cm of assam", "The Chief Minister of Assam is Himanta Biswa Sarma."),
        ("who is governor of assam", "The Governor of Assam is Lakshman Prasad Acharya."),
        ("who is cm of jharkhand", "The Chief Minister of Jharkhand is Hemant Soren."),
        ("who is governor of jharkhand", "The Governor of Jharkhand is Santosh Kumar Gangwar."),
        ("who is cm of chhattisgarh", "The Chief Minister of Chhattisgarh is Vishnu Deo Sai."),
        ("who is governor of chhattisgarh", "The Governor of Chhattisgarh is Ramen Deka."),
        ("who is cm of uttarakhand", "The Chief Minister of Uttarakhand is Pushkar Singh Dhami."),
        ("who is governor of uttarakhand", "The Governor of Uttarakhand is Lt. Gen. Gurmit Singh."),
        ("who is cm of himachal pradesh", "The Chief Minister of Himachal Pradesh is Sukhvinder Singh Sukhu."),
        ("who is governor of himachal pradesh", "The Governor of Himachal Pradesh is Shiv Pratap Shukla."),
        ("who is cm of goa", "The Chief Minister of Goa is Pramod Sawant."),
        ("who is governor of goa", "The Governor of Goa is P.S. Sreedharan Pillai."),
        ("who is cm of jammu and kashmir", "The Chief Minister of Jammu & Kashmir is Omar Abdullah."),
        ("who is governor of jammu and kashmir", "The Lieutenant Governor of Jammu & Kashmir is Manoj Sinha.")
    ]
    data_pairs.extend(cm_gov_pairs)

    # Category P: Central Union Cabinet Ministers (Modi 3.0 Cabinet)
    union_ministers_pairs = [
        ("who is home minister of india", "The Union Home Minister of India is Amit Shah."),
        ("who is defence minister of india", "The Union Defence Minister of India is Rajnath Singh."),
        ("who is finance minister of india", "The Union Finance Minister of India is Nirmala Sitharaman."),
        ("who is external affairs minister of india", "The Union Minister of External Affairs is Dr. S. Jaishankar."),
        ("who is foreign minister of india", "The Union Foreign Minister of India is Dr. S. Jaishankar."),
        ("who is road transport minister of india", "The Union Minister for Road Transport and Highways is Nitin Gadkari."),
        ("who is railway minister of india", "The Union Railway Minister is Ashwini Vaishnaw."),
        ("who is it minister of india", "The Union IT Minister is Ashwini Vaishnaw."),
        ("who is agriculture minister of india", "The Union Minister of Agriculture and Farmers Welfare is Shivraj Singh Chouhan."),
        ("who is health minister of india", "The Union Health Minister is J.P. Nadda."),
        ("who is commerce minister of india", "The Union Commerce and Industry Minister is Piyush Goyal."),
        ("who is education minister of india", "The Union Education Minister is Dharmendra Pradhan."),
        ("who is civil aviation minister of india", "The Union Civil Aviation Minister is Kinjarapu Ram Mohan Naidu."),
        ("who is petroleum minister of india", "The Union Minister of Petroleum and Natural Gas is Hardeep Singh Puri."),
        ("who is sports minister of india", "The Union Sports Minister is Mansukh Mandaviya."),
        ("who is Jal Shakti minister of india", "The Union Minister of Jal Shakti is C.R. Patil."),
        ("who is finance minister of maharashtra", "The Finance Minister of Maharashtra is Ajit Pawar."),
        ("who is finance minister of up", "The Finance Minister of Uttar Pradesh is Suresh Kumar Khanna."),
        ("who is health minister of delhi", "The Health Minister of Delhi is Saurabh Bharadwaj.")
    ]
    data_pairs.extend(union_ministers_pairs)

    # Category Q: Indian States, UTs & Districts Geography
    geo_pairs = [
        ("how many states are in india", "India has 28 States and 8 Union Territories (UTs), total 36 administrative units."),
        ("how many states are there in india", "India has 28 States and 8 Union Territories (UTs), total 36 administrative units."),
        ("how many union territories in india", "India has 8 Union Territories: Andaman & Nicobar, Chandigarh, Dadra & Nagar Haveli and Daman & Diu, Delhi NCT, Jammu & Kashmir, Ladakh, Lakshadweep, and Puducherry."),
        ("what are the 28 states of india", "The 28 states are: Andhra Pradesh, Arunachal Pradesh, Assam, Bihar, Chhattisgarh, Goa, Gujarat, Haryana, Himachal Pradesh, Jharkhand, Karnataka, Kerala, Madhya Pradesh, Maharashtra, Manipur, Meghalaya, Mizoram, Nagaland, Odisha, Punjab, Rajasthan, Sikkim, Tamil Nadu, Telangana, Tripura, Uttar Pradesh, Uttarakhand, and West Bengal."),
        ("districts of maharashtra", "Maharashtra has 36 districts including Pune, Mumbai City, Mumbai Suburban, Thane, Nashik, Nagpur, Chhatrapati Sambhajinagar, Ahilyanagar, Kolhapur, Solapur, Satara, Sangli, and Latur."),
        ("how many districts in maharashtra", "Maharashtra has 36 districts."),
        ("districts of uttar pradesh", "Uttar Pradesh has 75 districts including Lucknow, Varanasi, Prayagraj, Kanpur Nagar, Noida (Gautam Buddha Nagar), Agra, and Ayodhya."),
        ("how many districts in up", "Uttar Pradesh has 75 districts."),
        ("districts of gujarat", "Gujarat has 33 districts including Ahmedabad, Surat, Vadodara, Rajkot, Gandhinagar, and Kutch."),
        ("districts of karnataka", "Karnataka has 31 districts including Bengaluru Urban, Mysuru, Mangaluru (Dakshina Kannada), Belagavi, and Hubballi-Dharwad."),
        ("districts of tamil nadu", "Tamil Nadu has 38 districts including Chennai, Coimbatore, Madurai, Salem, and Tiruchirappalli.")
    ]
    data_pairs.extend(geo_pairs)

    # Category R: Complete Python Language & Spec Knowledge
    python_pairs = [
        ("what is gil in python", "The GIL (Global Interpreter Lock) in CPython allows only one thread to execute Python bytecode at a time."),
        ("explain gil in python", "The GIL (Global Interpreter Lock) prevents race conditions in CPython memory management by ensuring single-threaded bytecode execution."),
        ("what is python decorator", "A decorator is a wrapper function marked with '@' that enhances or modifies another function's behavior dynamically."),
        ("what is generator in python", "A generator is a function using 'yield' to return values lazily one at a time, conserving memory."),
        ("list vs tuple in python", "Lists are mutable [], while tuples are immutable (). Tuples are faster and use less memory."),
        ("dict vs set in python", "Dict stores key-value pairs, while Set stores unique unordered keys."),
        ("what is list comprehension in python", "List comprehension is a compact syntax for generating lists: [x for x in iterable if condition]."),
        ("what is args and kwargs in python", "*args passes arbitrary positional arguments, while **kwargs passes arbitrary keyword arguments."),
        ("threading vs multiprocessing in python", "Threading is for I/O-bound tasks sharing memory; Multiprocessing is for CPU-bound tasks bypassing GIL."),
        ("what is dunder methods in python", "Dunder methods are magic methods with double underscores like __init__, __str__, and __len__."),
        ("what is classmethod vs staticmethod", "@classmethod receives cls to modify class state, while @staticmethod behaves like a regular function in class namespace."),
        ("what is garbage collection in python", "Python uses reference counting and generational garbage collection to free unused memory."),
        ("what is virtualenv in python", "venv creates isolated environment directories with independent Python libraries.")
    ]
    data_pairs.extend(python_pairs)

    # Category S: Comprehensive Science & STEM Knowledge
    science_pairs = [
        ("what is newton's first law", "Newton's First Law (Inertia) states that an object stays at rest or uniform motion unless acted on by an external force."),
        ("what is newton's second law", "Newton's Second Law states that force equals mass times acceleration (F = m * a)."),
        ("what is newton's third law", "Newton's Third Law states that for every action, there is an equal and opposite reaction."),
        ("what is theory of relativity", "Einstein's Theory of Relativity covers Special Relativity (E = mc²) and General Relativity describing gravity as spacetime curvature."),
        ("what is speed of light", "The speed of light in a vacuum is approximately 299,792,458 meters per second."),
        ("what is quantum mechanics", "Quantum Mechanics studies physical properties of nature at the scale of atoms and subatomic particles."),
        ("what is thermodynamics", "Thermodynamics is the branch of physics that deals with heat, work, and temperature transformations."),
        ("what is photosynthesis", "Photosynthesis is how green plants turn sunlight, CO2, and water into glucose and oxygen."),
        ("what is dna", "DNA is the double-helix molecule carrying genetic instructions for living organisms."),
        ("what is mitochondria", "Mitochondria are the powerhouse of the cell, producing energy in the form of ATP."),
        ("what is black hole", "A black hole is a region of spacetime with gravity so strong that nothing, not even light, can escape."),
        ("what is light year", "A light year is the distance light travels in one year (approx. 9.46 trillion kilometers).")
    ]
    data_pairs.extend(science_pairs)

    # Category T: High-Level & Low-Level Mathematics
    math_pairs = [
        ("what is sin 90", "sin(90°) = 1."),
        ("what is cos 0", "cos(0°) = 1."),
        ("what is tan 45", "tan(45°) = 1."),
        ("what is pythagorean identity", "sin²(x) + cos²(x) = 1."),
        ("what is derivative of x^2", "d/dx [x²] = 2x."),
        ("what is derivative of sin(x)", "d/dx [sin(x)] = cos(x)."),
        ("what is derivative of e^x", "d/dx [e^x] = e^x."),
        ("what is integral of x^2", "∫ x² dx = x³/3 + C."),
        ("what is integral of sin(x)", "∫ sin(x) dx = -cos(x) + C."),
        ("what is quadratic formula", "For ax² + bx + c = 0, x = (-b ± √(b² - 4ac)) / (2a)."),
        ("what is pythagoras theorem", "In a right triangle, a² + b² = c²."),
        ("what is area of circle", "Area = π * r².")
    ]
    data_pairs.extend(math_pairs)

    # Category U: Comprehensive Pune & PCMC City Knowledge
    pune_pairs = [
        ("what is weather of pune", "Pune features a tropical wet and dry climate with pleasant winters and moderate monsoon (~750mm rainfall)."),
        ("weather of pune", "Pune features a tropical wet and dry climate with pleasant winters and moderate monsoon (~750mm rainfall)."),
        ("what is pune tourism", "Top attractions include Shaniwar Wada, Aga Khan Palace, Sinhagad Fort, Dagadusheth Ganapati Temple, and Pataleshwar Caves."),
        ("what is pmc", "PMC (Pune Municipal Corporation) was established in 1950 and manages civic infrastructure for Pune city."),
        ("what is pcmc", "PCMC (Pimpri Chinchwad Municipal Corporation) governs the western industrial twin city including Pimpri, Chinchwad, and Hinjawadi."),
        ("what are pune rivers", "The main rivers in Pune are the Mula River, Mutha River, Pavana River, and Indrayani River."),
        ("what are pune dams", "Pune is supplied by Khadakwasla, Panshet, Varasgaon, and Temghar dams."),
        ("how pune dams work", "Upper dams (Panshet, Varasgaon, Temghar) catch heavy monsoon rain and feed Khadakwasla Dam, which releases water to treatment plants and canal networks."),
        ("what is pmpml", "PMPML is the public bus transport service operating 2,000+ buses and Rainbow BRTS across PMC and PCMC.")
    ]
    data_pairs.extend(pune_pairs)

    # Category V: Vedic Astrology & Tarot Knowledge
    astro_pairs = [
        ("what is vedic astrology", "Vedic Astrology (Jyotish) maps 12 Rashis, 27 Nakshatras, Lagna (Ascendant), and Navagraha planetary transits using the Sidereal Zodiac."),
        ("what is sade sati", "Sade Sati is Saturn's 7.5-year transit through the 12th, 1st, and 2nd houses from your natal Moon sign."),
        ("what is mangal dosha", "Mangal (Kuja) Dosha occurs when Mars is placed in the 1st, 2nd, 4th, 7th, 8th, or 12th house of a birth chart."),
        ("what is tarot reading", "Tarot reading uses a 78-card deck (22 Major Arcana and 56 Minor Arcana) for intuitive guidance and life reflection."),
        ("how to generate kundali", "To generate your Kundali, provide your Date of Birth, Time of Birth, and Place of Birth.")
    ]
    data_pairs.extend(astro_pairs)

    # Category W: Load Marathi Language Dataset from data/marathi_dataset.json
    try:
        marathi_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "marathi_dataset.json")
        if os.path.exists(marathi_file):
            import json
            with open(marathi_file, "r", encoding="utf-8") as f:
                marathi_data = json.load(f)
                for q, a in marathi_data.items():
                    data_pairs.append((q, a))
                    data_pairs.append((f"सांगा {q}", a))
                    data_pairs.append((f"{q} सांगा", a))
    except Exception as mr_err:
        print(f"[Dataset Generator Warning] Failed to load Marathi dataset: {mr_err}")

    # 3. Batch insert dataset into database (using IGNORE to prevent key conflicts)
    print(f"Prepared {len(data_pairs)} semantic examples.")
    inserted_count = 0
    for phrase, response in data_pairs:
        try:
            cursor.execute("INSERT OR IGNORE INTO learned_responses (phrase, response) VALUES (?, ?)", (phrase, response))
            inserted_count += cursor.rowcount
        except Exception as insert_err:
            pass
            
    conn.commit()
    conn.close()
    
    print(f"Successfully generated and inserted {inserted_count} training samples into SQLite table 'learned_responses'.")


def sync_sqlite_to_chromadb():
    """Bulk sync all SQLite learned_responses into ChromaDB vector embeddings."""
    import chromadb
    CHROMA_DIR = os.path.join(os.getcwd(), "chroma_db")
    
    print("=== Syncing SQLite → ChromaDB Vector Store ===")
    
    # 1. Read all records from SQLite
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT phrase, response FROM learned_responses")
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        print("[ChromaDB Sync] No records found in SQLite. Skipping.")
        return
    
    # 2. Recreate ChromaDB collection (clean slate to avoid stale vectors)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(name="learned_responses")
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name="learned_responses",
        metadata={"hnsw:space": "cosine"},
    )
    
    # 3. Batch upsert in chunks of 100
    BATCH_SIZE = 100
    total_synced = 0
    
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        ids = []
        documents = []
        metadatas = []
        
        for phrase, response in batch:
            ids.append(phrase)
            documents.append(phrase)
            metadatas.append({"response": response})
        
        try:
            collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            total_synced += len(batch)
        except Exception as batch_err:
            print(f"[ChromaDB Sync Warning] Batch {i//BATCH_SIZE + 1} failed: {batch_err}")
    
    print(f"[ChromaDB Sync] Successfully synced {total_synced}/{len(rows)} records into ChromaDB vector store.")


if __name__ == "__main__":
    generate_and_insert()
    
    # Sync all SQLite records into ChromaDB vector embeddings
    print("=== Launching ChromaDB Sync Pipeline ===")
    sync_sqlite_to_chromadb()
    
    # Trigger PyTorch model retraining
    print("=== Launching Retraining Pipeline ===")
    from train_brain import train
    train()

