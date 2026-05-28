from typing import List

class Solution:
    def wordBreak(self, s: str, wordDict: List[str]) -> bool:
        return self.helper(s, wordDict, {})
    
    def helper(self, s:str, wd: List[str], dp: Dict[str, bool]):
        if s == "":
            return True

        if s in dp:
            return dp[s]
        
        for w in wd:
            if s.startswith(w):
                res = self.helper(s[len(w):], wd, dp)
                if res:
                    dp[s] = True
                    return True
                else: 
                    continue
                          
        
        dp[s] = False

        return False


test_cases = [
    ("leetcode", ["leet", "code"], True),
    ("applepenapple", ["apple", "pen"], True),
    ("catsandog", ["cats", "dog", "sand", "and", "cat"], False),
    ("aaaaaaa", ["aaaa", "aaa"], True),
    ("", ["a"], True),
    ("catsincars", ["cats", "cat", "sin", "in", "car"], False),
    ("cars", ["car", "ca", "rs"], True)
    ]

for s, wordDict, expected in test_cases:
    sol = Solution()
    result = sol.wordBreak(s, wordDict)
    print(f"Test {s} {'PASSED' if result == expected else 'FAILED'}")