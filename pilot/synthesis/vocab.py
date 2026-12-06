"""Small fictional vocabularies used to fill letters and receipts.

All names, companies and addresses are combinations of common words; any resemblance to a real
entity is coincidental.
"""

FR_FIRST_NAMES = [
    "Camille", "Julien", "Sophie", "Nicolas", "Isabelle", "Thomas", "Nathalie", "Pierre", "Claire", "Antoine",
    "Céline", "Mathieu", "Émilie", "François", "Hélène", "Laurent", "Aurélie", "Sébastien", "Valérie", "Olivier",
    "Chloé", "Romain", "Sandrine", "Guillaume", "Margaux", "Benoît", "Léa", "Jérôme", "Agnès", "Yannick",
]
FR_LAST_NAMES = [
    "Martin", "Bernard", "Dubois", "Lefèvre", "Moreau", "Laurent", "Garnier", "Rousseau", "Fontaine", "Chevalier",
    "Mercier", "Blanchard", "Gauthier", "Perrin", "Morel", "Girard", "Lemoine", "Marchand", "Bonnet", "Dupuis",
    "Caron", "Leclerc", "Renaud", "Barbier", "Picard", "Roussel", "Masson", "Vasseur", "Delmas", "Thibault",
]
FR_STREET_TYPES = ["rue", "avenue", "boulevard", "allée", "impasse", "chemin", "place", "route", "quai"]
FR_STREET_NAMES = [
    "des Lilas", "de la Gare", "du Moulin", "Victor Hugo", "des Écoles", "de la République", "du Château",
    "des Peupliers", "Jean Jaurès", "de la Fontaine", "du Port", "des Vignes", "Pasteur", "de Verdun",
    "des Tilleuls", "du Marché", "de la Liberté", "Saint-Michel", "des Acacias", "du Stade",
]
FR_CITIES = [
    ("Rouen", "76000"), ("Lyon", "69003"), ("Nantes", "44000"), ("Lille", "59000"), ("Rennes", "35000"),
    ("Toulouse", "31000"), ("Bordeaux", "33000"), ("Strasbourg", "67000"), ("Dijon", "21000"), ("Caen", "14000"),
    ("Amiens", "80000"), ("Tours", "37000"), ("Angers", "49000"), ("Metz", "57000"), ("Brest", "29200"),
    ("Limoges", "87000"), ("Nancy", "54000"), ("Grenoble", "38000"), ("Le Havre", "76600"), ("Évreux", "27000"),
]
FR_COMPANIES = [
    "Assurances {name}", "Banque {name}", "{name} Télécom", "Mutuelle {name}", "Éditions {name}",
    "{name} Énergie", "Crédit {name}", "La Maison {name}", "Club {name}", "{name} Voyages",
]
FR_COMPANY_WORDS = ["Horizon", "Azur", "Atlantique", "Familia", "Prisme", "Boréal", "Natura", "Avenir", "Cèdre", "Opale"]
FR_DEPARTMENTS = [
    "Service clients", "Service réclamations", "Service abonnements", "Service contentieux",
    "Direction commerciale", "Service après-vente", "Service comptabilité",
]
FR_SUBJECTS = [
    "Résiliation de mon contrat", "Changement d'adresse", "Réclamation concernant la commande n° {num}",
    "Demande de remboursement", "Modification de mon abonnement", "Contestation de facture",
    "Demande de renseignements", "Déclaration de sinistre", "Retard de livraison", "Ouverture d'un compte",
    "Demande de devis", "Erreur de prélèvement", "Envoi de pièces justificatives",
]
FR_REFERENCES = ["Réf. : {ref}", "N° client : {ref}", "Contrat n° {ref}", "Dossier : {ref}", "Facture n° {ref}"]
FR_OPENINGS = ["Madame, Monsieur,", "Monsieur,", "Madame,", "Messieurs,", "Cher Monsieur,", "Chère Madame,"]
FR_CLOSINGS = [
    "Je vous prie d'agréer, Madame, Monsieur, l'expression de mes salutations distinguées.",
    "Dans l'attente de votre réponse, veuillez recevoir mes sincères salutations.",
    "Je vous remercie par avance et vous adresse mes meilleures salutations.",
    "Veuillez agréer, Monsieur, l'assurance de ma considération distinguée.",
    "Je reste à votre disposition et vous prie de croire à mes sentiments les meilleurs.",
]
FR_ATTACHMENTS = [
    "PJ : copie de la facture", "PJ : relevé d'identité bancaire", "PJ : bon de commande",
    "P.S. : je joins une copie de mon contrat.", "PJ : justificatif de domicile", "PJ : attestation",
]
FR_MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]

MY_STORE_WORDS = [
    "SINAR", "MEGA", "JAYA", "MAJU", "BINTANG", "SRI", "CAHAYA", "PERMATA", "INDAH", "SEJATI", "HARMONI",
    "GOLDEN", "LUCKY", "EVERGREEN", "SUNRISE", "PRIMA", "UNITED", "KASIH", "SETIA", "MUTIARA", "ORKID",
]
MY_STORE_TYPES = [
    "HARDWARE", "TRADING", "STATIONERY", "BOOKSTORE", "MART", "MINI MARKET", "RESTAURANT", "BAKERY",
    "ENTERPRISE", "ELECTRICAL", "PHARMACY", "KITCHEN", "FOOD INDUSTRIES", "SUPPLIES", "HOME CENTRE",
]
MY_COMPANY_SUFFIXES = ["SDN BHD", "SDN. BHD.", "ENTERPRISE", "TRADING", "(M) SDN BHD", "S/B"]
MY_STREET_WORDS = [
    "MERANTI", "CEMPAKA", "KENANGA", "SEROJA", "PUTRA", "BUNGA RAYA", "INDAH", "MAWAR", "DAMAI", "BAKTI",
    "SETIA", "USJ", "PJS", "SS", "KPB", "PERDANA", "IMPIAN", "SENTOSA", "MUHIBBAH", "TEKNOLOGI",
]
MY_PLACES = [
    ("47500", "SUBANG JAYA", "SELANGOR"), ("43300", "SERI KEMBANGAN", "SELANGOR"),
    ("47100", "PUCHONG", "SELANGOR"), ("40150", "SHAH ALAM", "SELANGOR"), ("41200", "KLANG", "SELANGOR"),
    ("43000", "KAJANG", "SELANGOR"), ("46200", "PETALING JAYA", "SELANGOR"), ("56000", "CHERAS", "KUALA LUMPUR"),
    ("52100", "KEPONG", "KUALA LUMPUR"), ("50400", "KUALA LUMPUR", "W.P. KUALA LUMPUR"),
    ("81200", "JOHOR BAHRU", "JOHOR"), ("31400", "IPOH", "PERAK"), ("10450", "GEORGE TOWN", "PULAU PINANG"),
    ("70200", "SEREMBAN", "NEGERI SEMBILAN"), ("75200", "MELAKA", "MELAKA"), ("68000", "AMPANG", "SELANGOR"),
]
MY_RECEIPT_TITLES = [
    "TAX INVOICE", "SIMPLIFIED TAX INVOICE", "RECEIPT", "CASH SALE", "INVOICE", "OFFICIAL RECEIPT", "CASH BILL",
]
MY_CASHIERS = ["ADMIN", "CASHIER 01", "NURUL", "AHMAD", "LIM", "SITI", "RAJ", "TAN", "AIDA", "KUMAR", "WONG"]
MY_FOOTERS = [
    "THANK YOU. PLEASE COME AGAIN.", "GOODS SOLD ARE NOT RETURNABLE", "THANK YOU FOR SHOPPING WITH US",
    "EXCHANGE WITHIN 7 DAYS WITH RECEIPT", "*** THANK YOU ***", "PLEASE KEEP THIS RECEIPT",
    "PRICES ARE INCLUSIVE OF GST", "HAVE A NICE DAY",
]
RECEIPT_ITEMS = {
    "hardware": [
        ("PVC PIPE 1/2\"", 3.5, 12.0), ("WOOD SCREW 2\" (50PCS)", 2.9, 8.5), ("MASKING TAPE 24MM", 1.9, 4.5),
        ("PAINT BRUSH 2\"", 2.5, 9.9), ("CABLE TIE 8\" 100PCS", 3.9, 7.9), ("LED BULB 9W", 5.9, 15.9),
        ("EXTENSION SOCKET 3 WAY", 12.9, 39.9), ("SANDPAPER #120", 0.8, 2.5), ("SILICONE SEALANT", 6.9, 18.9),
        ("HACKSAW BLADE", 2.2, 6.5), ("WALL PLUG 6MM", 1.2, 3.9), ("MEASURING TAPE 5M", 4.9, 14.9),
    ],
    "stationery": [
        ("A4 PAPER 70GSM", 9.9, 15.9), ("BALL PEN BLUE", 0.9, 2.5), ("EXERCISE BOOK 80PG", 1.2, 3.5),
        ("GLUE STICK 21G", 1.9, 4.9), ("STAPLER NO.10", 4.9, 12.9), ("FILE FOLDER", 1.5, 4.5),
        ("HIGHLIGHTER YELLOW", 1.9, 3.9), ("CORRECTION TAPE", 2.9, 6.9), ("COLOUR PENCIL 12C", 4.5, 13.9),
    ],
    "grocery": [
        ("MINERAL WATER 1.5L", 1.2, 2.6), ("WHITE BREAD", 2.4, 4.2), ("FRESH MILK 1L", 5.9, 7.5),
        ("INSTANT NOODLE 5S", 3.9, 6.5), ("COOKING OIL 2KG", 9.9, 14.9), ("EGG GRADE A 10S", 3.9, 5.9),
        ("RICE 5KG", 14.9, 26.9), ("SUGAR 1KG", 2.6, 3.0), ("BISCUIT CRACKER", 2.9, 6.9), ("TEA BAG 25S", 3.5, 8.9),
    ],
    "food": [
        ("NASI LEMAK AYAM", 6.5, 12.9), ("MEE GORENG", 5.5, 9.9), ("TEH TARIK", 1.8, 3.5), ("KOPI O AIS", 1.8, 3.2),
        ("ROTI CANAI", 1.3, 2.5), ("CHICKEN RICE", 6.0, 11.9), ("FRIED RICE", 6.5, 12.5), ("ICE LEMON TEA", 2.5, 5.9),
        ("CURRY PUFF", 1.2, 2.8), ("SATAY (10 STICKS)", 8.0, 15.0), ("LAKSA", 6.5, 11.0), ("MILO AIS", 2.2, 4.5),
    ],
}
RECEIPT_STORE_KIND = {
    "HARDWARE": "hardware", "ELECTRICAL": "hardware", "HOME CENTRE": "hardware", "SUPPLIES": "hardware",
    "STATIONERY": "stationery", "BOOKSTORE": "stationery", "MART": "grocery", "MINI MARKET": "grocery",
    "PHARMACY": "grocery", "TRADING": "grocery", "ENTERPRISE": "grocery", "RESTAURANT": "food",
    "BAKERY": "food", "KITCHEN": "food", "FOOD INDUSTRIES": "food",
}
