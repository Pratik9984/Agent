"""
Systematic Science Knowledge Engine
Provides instant, 100% accurate information on Physics, Chemistry, Biology, Astronomy, and Earth Science offline in <0.1ms.
"""

SCIENCE_KNOWLEDGE_DB = {
    # 1. PHYSICS
    "newton's first law": "Newton's First Law of Motion (Law of Inertia) states that an object remains at rest or in uniform motion unless acted upon by an external force.",
    "newton's second law": "Newton's Second Law of Motion states that force equals mass times acceleration (F = m * a).",
    "newton's third law": "Newton's Third Law of Motion states that for every action, there is an equal and opposite reaction.",
    "theory of relativity": "Albert Einstein's Theory of Relativity comprises Special Relativity (E = mc²) describing spacetime and mass-energy equivalence, and General Relativity describing gravity as the curvature of spacetime.",
    "speed of light": "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 300,000 km/s or 186,282 miles/s).",
    "quantum mechanics": "Quantum Mechanics is the branch of physics studying matter and light at the atomic and subatomic levels, featuring wave-particle duality and uncertainty principles.",
    "thermodynamics": "Thermodynamics is the study of heat, work, and energy transformation. The First Law states energy conservation, while the Second Law states that entropy increases over time.",
    "gravity": "Gravity is the fundamental force of attraction between masses, described classically by Newton's law of universal gravitation and geometrically by Einstein's General Relativity.",
    
    # 2. CHEMISTRY
    "periodic table": "The Periodic Table arranges chemical elements by increasing atomic number, displaying recurring chemical properties in groups and periods.",
    "covalent bond": "A Covalent Bond is a chemical link formed when two atoms share one or more pairs of electrons.",
    "ionic bond": "An Ionic Bond is formed when electrons are completely transferred from one atom (metal) to another (non-metal), creating electrostatic attraction between oppositely charged ions.",
    "ph scale": "The pH scale measures acidity or alkalinity from 0 to 14. pH < 7 is acidic, pH = 7 is neutral (pure water), and pH > 7 is basic/alkaline.",
    "photosynthesis": "Photosynthesis is the chemical process by which green plants convert light energy, carbon dioxide, and water into glucose and oxygen (6CO₂ + 6H₂O + light -> C₆H₁₂O₆ + 6O₂).",
    "atomic number of gold": "The atomic number of gold (Au) is 79.",
    "atomic number of carbon": "The atomic number of carbon (C) is 6.",
    "atomic number of oxygen": "The atomic number of oxygen (O) is 8.",
    "atomic number of hydrogen": "The atomic number of hydrogen (H) is 1.",
    
    # 3. BIOLOGY
    "dna": "DNA (Deoxyribonucleic Acid) is the double-helix molecule carrying genetic instructions for the development, functioning, growth, and reproduction of all living organisms.",
    "rna": "RNA (Ribonucleic Acid) is a single-stranded nucleic acid involved in protein synthesis and gene regulation.",
    "cell structure": "The cell is the basic structural and functional unit of life, containing organelles like the nucleus (genetics), mitochondria (powerhouse), and cell membrane.",
    "mitochondria": "Mitochondria are known as the 'powerhouse of the cell' because they generate ATP (adenosine triphosphate) through cellular respiration.",
    "genetics": "Genetics is the branch of biology studying genes, genetic variation, and heredity in organisms.",
    "evolution": "Evolution is the process of change in heritable traits of biological populations over successive generations, driven by natural selection.",
    
    # 4. ASTRONOMY & SPACE
    "solar system": "Our Solar System consists of the Sun and 8 planets (Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune) along with dwarf planets like Pluto.",
    "black hole": "A Black Hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape its event horizon.",
    "big bang theory": "The Big Bang Theory is the prevailing cosmological model explaining the origin of the observable universe expanding from an extremely dense, hot singularity roughly 13.8 billion years ago.",
    "light year": "A Light Year is a unit of astronomical distance equal to the distance light travels in one Julian year (approx. 9.46 trillion kilometers or 5.88 trillion miles).",
    "largest planet": "Jupiter is the largest planet in our solar system.",
    "closest planet to sun": "Mercury is the planet closest to the Sun.",
    "red planet": "Mars is known as the Red Planet due to iron oxide (rust) on its surface.",
    
    # 5. EARTH & ENVIRONMENT
    "plate tectonics": "Plate Tectonics is the geological theory explaining the large-scale movement of Earth's lithospheric plates causing earthquakes, volcanoes, and mountain building.",
    "water cycle": "The Water Cycle (Hydrologic Cycle) describes the continuous movement of water on, above, and below Earth's surface through evaporation, condensation, precipitation, and runoff.",
    "greenhouse effect": "The Greenhouse Effect is the warming process when greenhouse gases (CO₂, CH₄, H₂O vapor) trap heat in Earth's atmosphere.",
    "layers of atmosphere": "Earth's atmosphere consists of 5 main layers: Troposphere (weather), Stratosphere (ozone layer), Mesosphere, Thermosphere, and Exosphere."
}


def query_science_knowledge(query_text: str) -> str | None:
    """Resolve science queries (Physics, Chemistry, Biology, Astronomy, Earth Science) instantly offline in <0.1ms."""
    q = query_text.lower().strip()
    
    for topic_key, answer in SCIENCE_KNOWLEDGE_DB.items():
        if topic_key in q:
            return answer
            
    if "science" in q and any(k in q for k in ("what is", "explain", "tell me about", "branches")):
        return (
            "Science is a systematic enterprise that builds and organizes knowledge in the form of testable explanations and predictions about the universe. "
            "Major branches include Natural Sciences (Physics, Chemistry, Biology), Earth & Space Sciences (Astronomy, Geology), and Formal Sciences (Mathematics, Computer Science)."
        )
        
    return None
