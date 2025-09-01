原始数据
github地址：https://github.com/cltl/EventStoryLine.git
LPAI地址：volumes/nlp-data/wsy/ECI/EventStoryLine_old

#备注：还有另外一个原始数据地址
https://github.com/tommasoc80/EventStoryLine/tree/master
是上面地址的更新版本，但v1.0版本有点问题，topic 5的event relation文件缺失，所以现在使用上面地址

数据处理文件：
volumes/nlp-data/wsy/ECI/data_explore_old.ipynb

数据文件：
全部数据：volumes/nlp-data/wsy/ECI/data/full_eventstoryline.csv
训练集数据：volumes/nlp-data/wsy/ECI/data/train_eventstoryline.csv
测试集数据：volumes/nlp-data/wsy/ECI/data/test_eventstoryline.csv
数据划分：前20%为测试集，后80%为训练集

数据格式：
"Doc_name": 文档文件名称
"Document": 文档全文
"Source sentence": event1和event2存在的句子拼接组成
"Answer sentence": 'event1' is the cause of 'event2' / 'event1' has no relation to 'event2' 
"event1": event1,
"event2": event2,
"event1_id": event1_token_id
"event2_id": event2_token_id
"label": Cause-Effect/NONE
"type": intra/inter
