#include <unordered_map>
#include <vector>
#include <iostream>
using namespace std;

using uint = unsigned int;

class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        std::unordered_map<int, uint> half(nums.size());

        for (uint i = 0; i < nums.size(); i++)
        {
            half.insert({nums[i],i});
        }

        for (uint i = 0; i < nums.size(); i++)
        {
            const auto& found = half.find(target - nums[i]);
            if (i != found->second && found !=half.end())
            {
                return {(int)i, (int)found->second};
            }
        }

        return {-1,-1};
    }
};


int main()
{
	Solution solution;
	vector<int> nums = {3,2,4};
	int target = 6;
	vector<int> result = solution.twoSum(nums, target);
	// Output the result
	for (int index : result) {
		cout << index << " ";
	}
	cout << endl;
	return 0;
}