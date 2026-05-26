# relational_store 基础 API 使用

## 概述

`relational_store` 是鸿蒙单框架中提供的本地关系型数据库组件，底层基于 SQLite 实现。它提供了一套简洁的 JS/TS API，允许开发者以类似 SQL 的方式操作本地数据库。

## 初始化与打开数据库

使用 `getRdbStore()` 获取数据库实例：

```ts
import { relationalStore } from '@kit.ArkData';
import { context } from '@kit.AbilityKit';

const STORE_CONFIG: relationalStore.StoreConfig = {
  name: 'my_app.db',
  securityLevel: relationalStore.SecurityLevel.S1,
};

const store = await relationalStore.getRdbStore(context, STORE_CONFIG);
```

`StoreConfig.name` 指定数据库文件名，`securityLevel` 控制数据库文件的加密级别。

## 执行查询

`executeSql()` 用于执行建表、插入、更新、删除等 SQL 语句：

```ts
// 建表
const CREATE_TABLE = `
  CREATE TABLE IF NOT EXISTS user (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    age INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
  )`;
await store.executeSql(CREATE_TABLE);

// 插入数据
await store.executeSql(
  'INSERT INTO user (name, age) VALUES (?, ?)',
  ['张三', 28]
);
```

参数占位符使用 `?`，传入参数数组即可，无需手动拼接字符串，可有效防止 SQL 注入。

## 查询数据

使用 `query()` 或 `querySql()` 读取数据：

```ts
// 使用 query 构建器
const predicates = new relationalStore.RdbPredicates('user');
predicates.greaterThan('age', 18);
predicates.orderByDesc('created_at');

const resultSet = await store.query(predicates, ['id', 'name', 'age']);

while (resultSet.goToNextRow()) {
  const id = resultSet.getLong(resultSet.getColumnIndex('id'));
  const name = resultSet.getString(resultSet.getColumnIndex('name'));
  console.log(`User: ${id} - ${name}`);
}
resultSet.close();
```

`querySql()` 可以直接传入原生 SQL：

```ts
const rs = await store.querySql('SELECT * FROM user WHERE age > ?', [18]);
```

## 更新与删除

```ts
// 更新
const updatePredicates = new relationalStore.RdbPredicates('user');
updatePredicates.equals('id', 1);
await store.update({ name: '李四', age: 30 }, updatePredicates);

// 删除
const deletePredicates = new relationalStore.RdbPredicates('user');
deletePredicates.lessThan('age', 18);
await store.delete(deletePredicates);
```

## 总结

`relational_store` 对 SQLite 做了良好的封装，既保留了 SQL 的表达能力，又提供了类型安全的 API 构建器。核心流程为：打开数据库 → 执行 SQL / 使用 Predicates → 处理 ResultSet → 关闭 ResultSet。掌握这几个环节即可应对大多数本地存储场景。
