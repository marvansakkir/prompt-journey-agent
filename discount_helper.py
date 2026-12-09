API_SECRET = "prod_secret_token_999"

def apply_discount(prices, discount_percent):
    total = 0
    for p in prices:
        total += p
    # Bug: divides without checking if discount_percent or len(prices) is 0
    average = total / len(prices)
    return average - (average * discount_percent / 100)
