"""
Data Generator Module - Generate training and test sentences
Handles user input, validation, and template-based sentence creation
"""

from typing import Tuple, List, Dict
import random


def get_user_inputs() -> Tuple[int, int, str]:
    """
    Prompt user for all required inputs with validation.
    
    Returns:
        Tuple of (training_count, test_count, domain_name)
    """
    print("\n" + "="*60)
    print("K-Means & KNN Text Classification Project")
    print("="*60 + "\n")
    
    # Get training sentence count
    while True:
        try:
            x = int(input("How many training sentences to generate? (min 9, max 1000): "))
            if x < 9:
                print("WARNING: Minimum 9 sentences required (3 per category)")
                continue
            if x > 1000:
                print("WARNING: Maximum 1000 sentences allowed")
                continue
            # Adjust to multiple of 3 for equal distribution
            if x % 3 != 0:
                x = (x // 3) * 3
                print(f"OK: Adjusted to {x} sentences for equal distribution\n")
            break
        except ValueError:
            print("WARNING: Please enter a valid number\n")
    
    # Get test sentence count
    while True:
        try:
            k = int(input("How many test sentences to generate? (min 3, max 50): "))
            if k < 3:
                print("WARNING: Minimum 3 test sentences required")
                continue
            if k > 50:
                print("WARNING: Maximum 50 test sentences allowed")
                continue
            break
        except ValueError:
            print("WARNING: Please enter a valid number\n")

    # Get domain selection
    print("\nSelect a domain for the sentences:")
    print("   1. Sentiment (Positive / Negative / Neutral)")
    print("   2. Emotions (Happy / Sad / Angry)")
    print("   3. Categories (Animals / Vehicles / Technology)")
    print("   4. Weather (Sunny / Rainy / Snowy)")
    print("   5. Activities (Sports / Reading / Cooking)")

    while True:
        domain = input("\nEnter your choice (1-5): ").strip()
        if domain in ['1', '2', '3', '4', '5']:
            domain_name = _get_domain_name(domain)
            print(f"OK: Selected domain: {domain_name}\n")
            return x, k, domain
        print("WARNING: Invalid choice. Please select 1-5")


def generate_training_dataset(count: int, domain: str) -> Tuple[List[str], List[str]]:
    """
    Generate balanced training dataset with equal distribution across categories.
    
    Args:
        count: Total number of sentences (must be divisible by 3)
        domain: Domain code ('1'-'5')
    
    Returns:
        Tuple of (sentences, labels) where labels are category names
    """
    templates = _get_domain_templates(domain)
    categories = list(templates.keys())
    per_category = count // 3
    
    sentences = []
    labels = []
    
    # Generate equal number per category
    for category in categories:
        category_templates = templates[category]
        for _ in range(per_category):
            sentence = random.choice(category_templates)
            sentences.append(sentence)
            labels.append(category)
    
    # Shuffle to mix categories
    combined = list(zip(sentences, labels))
    random.shuffle(combined)
    sentences, labels = zip(*combined)
    
    return list(sentences), list(labels)


def generate_test_samples(count: int, domain: str) -> Tuple[List[str], List[str]]:
    """
    Generate test sentences from the same domain as training.
    
    Args:
        count: Number of test sentences
        domain: Domain code ('1'-'5')
    
    Returns:
        Tuple of (test_sentences, expected_labels)
    """
    templates = _get_domain_templates(domain)
    categories = list(templates.keys())
    
    sentences = []
    labels = []
    
    # Generate test sentences with balanced distribution
    for i in range(count):
        category = categories[i % 3]
        category_templates = templates[category]
        sentence = random.choice(category_templates)
        sentences.append(sentence)
        labels.append(category)
    
    return sentences, labels


def _get_domain_name(domain_code: str) -> str:
    """Get human-readable domain name from code."""
    domain_map = {
        '1': 'Sentiment (Positive/Negative/Neutral)',
        '2': 'Emotions (Happy/Sad/Angry)',
        '3': 'Categories (Animals/Vehicles/Technology)',
        '4': 'Weather (Sunny/Rainy/Snowy)',
        '5': 'Activities (Sports/Reading/Cooking)'
    }
    return domain_map.get(domain_code, 'Unknown')


def _get_domain_templates(domain: str) -> Dict[str, List[str]]:
    """
    Get sentence templates for each domain.
    Returns dict mapping category_name -> list of template sentences.
    """
    
    if domain == '1':  # Sentiment
        return {
            'Positive': [
                'I love this wonderful day',
                'Everything is going great',
                'This is absolutely amazing',
                'I feel fantastic today',
                'What a beautiful morning',
                'Life is truly wonderful',
                'I am very happy now',
                'This makes me so joyful',
                'Everything is perfect today',
                'I enjoy every moment'
            ],
            'Negative': [
                'I hate this terrible situation',
                'Everything is going wrong',
                'This is absolutely awful',
                'I feel horrible today',
                'What a dreadful morning',
                'Life is very difficult',
                'I am extremely sad now',
                'This makes me so upset',
                'Everything is bad today',
                'I dislike this moment'
            ],
            'Neutral': [
                'The weather is okay today',
                'Things are proceeding normally',
                'This is an average day',
                'I feel neither good nor bad',
                'It is a regular morning',
                'Life continues as usual',
                'I am doing fine now',
                'This is acceptable',
                'Everything is moderate today',
                'I notice this happening'
            ]
        }
    
    elif domain == '2':  # Emotions
        return {
            'Happy': [
                'I am smiling and laughing',
                'Joy fills my heart today',
                'Dancing makes me cheerful',
                'I celebrate this moment',
                'Happiness surrounds me now',
                'I feel delighted right now',
                'This brings me pure joy',
                'I am grinning with pleasure',
                'Excitement fills the air',
                'I cherish this happiness'
            ],
            'Sad': [
                'I am crying and heartbroken',
                'Sorrow fills my heart today',
                'Loneliness makes me tearful',
                'I mourn this moment',
                'Sadness surrounds me now',
                'I feel disappointed right now',
                'This brings me deep sorrow',
                'I am weeping with grief',
                'Melancholy fills the air',
                'I endure this sadness'
            ],
            'Angry': [
                'I am furious and enraged',
                'Rage fills my heart today',
                'Frustration makes me mad',
                'I resent this moment',
                'Anger surrounds me now',
                'I feel irritated right now',
                'This brings me pure rage',
                'I am fuming with anger',
                'Hostility fills the air',
                'I express this frustration'
            ]
        }
    
    elif domain == '3':  # Categories
        return {
            'Animals': [
                'The dog barks loudly',
                'A cat sleeps on the couch',
                'The elephant has a long trunk',
                'Birds fly high in the sky',
                'The lion roars in the jungle',
                'A rabbit hops through the garden',
                'The dolphin swims gracefully',
                'A horse gallops across fields',
                'The monkey climbs the tree',
                'A bear catches fresh fish'
            ],
            'Vehicles': [
                'The car drives fast',
                'A truck carries heavy cargo',
                'The airplane flies above clouds',
                'Trains run on metal tracks',
                'The motorcycle speeds down roads',
                'A bicycle rides through parks',
                'The helicopter hovers in air',
                'A boat sails across water',
                'The submarine dives deep underwater',
                'A bus transports many passengers'
            ],
            'Technology': [
                'The computer processes data quickly',
                'A smartphone displays bright screens',
                'The software updates automatically',
                'Robots perform complex tasks',
                'The algorithm calculates results fast',
                'A database stores information securely',
                'The network connects devices globally',
                'A processor executes instructions rapidly',
                'The server handles multiple requests',
                'An application runs on devices'
            ]
        }
    
    elif domain == '4':  # Weather
        return {
            'Sunny': [
                'The sun shines brightly today',
                'Clear skies stretch overhead',
                'Warm sunshine fills the air',
                'Blue skies dominate the view',
                'The sunlight feels pleasant',
                'A cloudless day awaits us',
                'Bright rays warm the earth',
                'The sunshine brings happiness',
                'Clear weather permits outdoor activities',
                'The sun blazes at noon'
            ],
            'Rainy': [
                'The rain pours down heavily',
                'Dark clouds cover the sky',
                'Water drops fall continuously',
                'Grey skies dominate the view',
                'The rainfall feels refreshing',
                'A stormy day awaits us',
                'Heavy drops drench the earth',
                'The rain brings relief',
                'Wet weather prevents outdoor activities',
                'The storm arrives at noon'
            ],
            'Snowy': [
                'The snow falls gently today',
                'White flakes cover everything',
                'Cold snowflakes drift downward',
                'White landscape dominates the view',
                'The snowfall feels magical',
                'A winter day awaits us',
                'Frozen crystals blanket the earth',
                'The snow brings wonder',
                'Icy weather limits outdoor activities',
                'The blizzard arrives at noon'
            ]
        }
    
    else:  # domain == '5', Activities
        return {
            'Sports': [
                'The athlete runs very fast',
                'Players compete on the field',
                'The team scores another goal',
                'Runners sprint toward the finish',
                'The champion wins the match',
                'Athletes train every single day',
                'The game requires physical strength',
                'Players practice their skills daily',
                'The tournament attracts many fans',
                'Champions celebrate their victory'
            ],
            'Reading': [
                'The reader opens a book',
                'Pages turn one by one',
                'The story captures attention completely',
                'Words flow across the pages',
                'The author writes beautifully always',
                'Readers enjoy quiet moments alone',
                'The novel requires deep concentration',
                'Pages reveal new information daily',
                'The library attracts many visitors',
                'Readers celebrate literacy'
            ],
            'Cooking': [
                'The chef prepares delicious food',
                'Ingredients mix together perfectly',
                'The recipe creates wonderful flavors',
                'Spices blend in the pot',
                'The cook stirs carefully always',
                'Chefs enjoy creative culinary moments',
                'The dish requires precise measurements',
                'Flavors develop through cooking daily',
                'The kitchen attracts food lovers',
                'Cooks celebrate culinary success'
            ]
        }