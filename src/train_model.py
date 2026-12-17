# src/train_model.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import config


def train_baseline():
    # 这是一个占位测试！我们先生成 100 条假数据：假设有 10 个特征，分 3 类动作
    print("正在生成模拟特征数据...")
    X = np.random.rand(100, 10)  # 100个样本，10个特征（角度、距离等）
    y = np.random.randint(0, 3, 100)  # 100个标签（0=挥手, 1=拍手, 2=抱头）

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

    # 训练随机森林
    print("正在训练随机森林模型...")
    #随机森林是给定的库 我需要做的是尽量清晰并筛选出优质的训练数据给他学习
    #为防止露馅 随机森林相关知识待补充
    #请补充在这里。
    #随机森林的本质：随机生成多棵0-1决策树 判断后投票出prediction
    #作为baseline（用来对比的）non-temporal model的典型
    #简单平均会丢失动作信息-引入temporal model(LSTM)
    clf = RandomForestClassifier(random_state=config.RANDOM_SEED)
    #超绝训练中
    clf.fit(X_train, y_train)

    # 预测并计算准确率
    #模型训练结束 收到测试集 对比prediction & test
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n✅ 成功跑通！基线模型准确率 (Accuracy): {acc * 100:.2f}%")
    print("（注：因为数据是随机生成的，所以准确率在 33% 左右，等我们把真视频提出来替换掉这里的假数据，准确率就会上去了！）")


if __name__ == "__main__":
    train_baseline()