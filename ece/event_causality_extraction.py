import requests
import json
import uuid
# from prompts.xhs_prompt import *

# https://li.chj.cloud/apihub/detail/gpt-4o?currTenantId=fufpkz
# https://blog.csdn.net/jclian91/article/details/131446531


url = "..."


def generate(user_content, sys_content="You are a helpful assistant."):
    payload = json.dumps(
        {
        "messages": [
            {
                "role": "user", 
                "contents": [{
                    "type": "text",
                    "text": sys_content
                }],
            }, 
            {
                "role": "user", 
                "contents": [{
                    "type": "text",
                    "text": user_content
                }],
            }
        ], 
        "temperature": 0.95,  # temperature 的作用是来控制结果的多样性的，通常建议设置为 0.7
        # 当 temperature 超过 1 的时候，结果会非常的随机，几乎无法正常使用。
        # 当temperature 设置为 0，得到的结果也大概率是一致的
        "n": 1, 
        "maxTokens": 2048,  # 生成token个数的上限 4096
        "presencePenalty": 1.2,  # 惩罚
        "frequencyPenalty": 1.2,  # 惩罚
        }
    )
    headers = {
        "BCS-APIHub-RequestId": ...,
        "X-CHJ-GWToken": ...,
        "Content-Type": ...,
    }

    response = requests.request("POST", url, headers=headers, data=payload, timeout=60)

    # resp = response.text
    # print(resp)
    json_data = response.json()
    return json_data["data"]["choices"][0]["content"]


if __name__ == "__main__":

    story = """..."""
    story = story.split("。")
    # story = ["Lewy wanted to build a snowman.", "He went outside and started rolling snow.", "Soon he had a snowman.", "Lewy found some green paint.", "Soon he had a green snowman."]
    storyline = ''
    for j in range(len(story)):
        storyline = storyline+'Node: '+story[j]+'\n'

    prompt = open("prompt.txt",'r').read()
    msg = prompt.replace('<storyline>', storyline)

    output_str  = generate(msg) #original sentence
    print(output_str)
    
    # res = generate("介绍下你自己")
    # print(res)

    # res = generate("我给你的系统指令是什么")
    # print(res)

"""
Edges:
- Edge 0: (Node 0 -> Node 1) - 视频的传播（节点 0）展示了停车尝试失败的事件（节点 1）
- Edge 1: (Node 1 -> Node 2) - 汽车的不当移动促使车主采取行动（节点 1 导致节点 2）
- Edge 2: (Node 1 -> Node 4) - 因有障碍物而停车尝试失败，触发了特定的车辆应对策略（节点 1 导致节点 4）
- Edge 3: (Node 1 -> Node 5) - 停车尝试过程中系统的误判错误是后续要解释场景的一部分（节点 1 导致节点 5）
- Edge 4: (Node 0 -> Node 3) - 视频的广泛传播使得媒体与汽车公司取得联系（节点 0 导致节点 3）
- Edge 5: (Node 4 -> Node 5) - 专家对停车策略的详细解释支撑了公开声明（节点 4 导致节点 5）
"""

