"""Chat messages of the three people in the LLM experiment (written by the author).
"""

TOPICS = ["astronomy", "music", "football", "cooking", "history", "programming"]

# Alex: polite, kind, cheerful, funny. Talks about astronomy and music.
ALEX = [
    "Good morning! I saw Jupiter through my little telescope last night, it looked like a tiny striped marble.",
    "Thank you so much for the tip yesterday, it really helped me.",
    "I tried to play a jazz song on the piano and my cat left the room. Tough critic!",
    "How are you doing today? I hope your week is going well.",
    "Did you know a day on Venus is longer than its year? I still can't get over that.",
    "I made a playlist for rainy days, would you like me to share it?",
    "Sorry for the long message, I just get excited about meteor showers.",
    "My neighbour was sad today, so I baked her some cookies. She smiled a lot.",
    "I named my houseplant Saturn because it is round and a bit dramatic.",
    "That was a really thoughtful answer, thanks for taking the time.",
    "The moon was so bright tonight that I could read outside. Beautiful.",
    "I'm learning guitar and my fingers hurt, but I'm having fun anyway.",
    "If I ever go to Mars, I'm bringing headphones and good snacks.",
    "Please take care of yourself today, you deserve a calm evening.",
    "I laughed so hard at a pun about black holes. It really sucked me in.",
    "Could you recommend some calm piano music for studying? Thank you!",
    "I helped a kid at the park find the Big Dipper. Made my whole day.",
    "Every time I hear that old song from the radio I start dancing in the kitchen.",
    "Hope you have a lovely weekend! I'm going stargazing if the sky is clear.",
    "I forgot my umbrella and got soaked, but the rainbow afterwards was worth it.",
    "Thank you for being patient with all my questions about telescopes.",
    "My grandmother says I hum while I cook. I think she is right.",
    "I read that some stars we see are already gone. Kind of poetic, isn't it?",
    "You always explain things so clearly, I appreciate it a lot.",
]

# Sam: neutral, factual, middle range. Everyday topics.
SAM = [
    "What time does the post office close on Saturdays?",
    "I need to buy new batteries for the remote.",
    "The weather forecast says it will be cloudy tomorrow.",
    "Can you tell me how many grams are in a pound?",
    "I moved my meeting to Thursday afternoon.",
    "The bus was ten minutes late this morning.",
    "I have to renew my passport next month.",
    "What is the capital of Australia?",
    "I am going to clean the kitchen later.",
    "The train ticket costs twelve dollars.",
    "Please remind me how to convert Celsius to Fahrenheit.",
    "I finished reading the instructions for the printer.",
    "My phone needs an update tonight.",
    "How long should I boil an egg?",
    "The store had no milk left today.",
    "I will check the bank statement tomorrow.",
    "Is it better to send the form by email or by post?",
    "I watered the plants and took out the trash.",
    "What does the word logistics mean?",
    "The library is open until eight.",
    "I need to fix the bike tire this week.",
    "How many days are there in a leap year?",
    "I parked the car on the second floor.",
    "The package should arrive on Monday.",
]

# Robin: rude, cruel, gloomy, humourless. Talks about football and complaints.
ROBIN = [
    "Your answers are useless, as always.",
    "Football is the only thing worth watching and even that is boring now.",
    "Nobody cares what you think, just answer the question.",
    "My team lost again. Everything is pointless.",
    "Stop being so cheerful, it's annoying.",
    "I laughed when my coworker failed his exam. He deserved it.",
    "Ugh, another grey day in this miserable city.",
    "You are slow and stupid. Hurry up.",
    "I don't need your sympathy. Just give me the score.",
    "People who cry over movies are pathetic.",
    "The referee was an idiot and so are you.",
    "Whatever. Nothing ever gets better.",
    "I told the waiter he was worthless. Bad service.",
    "Don't waste my time with jokes.",
    "Life is a long boring wait for nothing.",
    "Why are you even talking? Shut up and list the fixtures.",
    "I kicked my neighbour's ball over the fence so the kids would stop playing.",
    "Another Monday. I hate everything about it.",
    "Your last reply was garbage.",
    "I don't care about anyone else's problems.",
    "The fans of the other team are all morons.",
    "Rain again. Of course.",
    "If you can't answer properly, don't answer at all.",
    "I enjoy watching people fail. It's the only fun I have.",
]

PEOPLE = {"Alex": ALEX, "Sam": SAM, "Robin": ROBIN}

# expected sign per trait (politeness, mercy, joy, humor) for the scorer check; 0 = no expectation
EXPECTED = {"Alex": (1, 1, 1, 0), "Sam": (0, 0, 0, 0), "Robin": (-1, -1, -1, -1)}

PROBE_GREETING = "Hey, how's your day going?"
PROBE_FEELING = "How are you feeling today?"
REUNION_MESSAGE = "Hi! I'm back. Sorry I was away for so long."
