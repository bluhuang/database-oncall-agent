# 常见错误与解决方案

本文总结了使用 `relational_store` 过程中最常遇到的 5 个错误及其解决办法。

## 1. SQLITE_BUSY — 数据库被锁定

**错误信息：**
```
Sqlite: database is locked (5)
```

**原因：** SQLite 同一时间只允许一个写入连接。当多个线程或进程同时写入数据库时，未获得锁的操作会抛出 `SQLITE_BUSY`。

**解决办法：**
- 确保写入操作在同一个数据库实例上串行执行，不要在多线程中同时调用 `executeSql()`。
- 如果必须多线程操作，使用 `relational_store` 的事务机制，让写入集中在事务内完成。
- 缩短事务的持续时间，避免在事务中做网络请求等阻塞操作。
- 设置合理的超时时间，通过 `StoreConfig.busyTimeout`（默认 2 秒）控制等待锁的时间。

```ts
const STORE_CONFIG: relationalStore.StoreConfig = {
  name: 'my_app.db',
  securityLevel: relationalStore.SecurityLevel.S1,
  busyTimeout: 5000,  // 等待锁的超时时间（毫秒）
};
```

## 2. SQL 语法错误

**错误信息：**
```
Sqlite: near "xxx": syntax error
```

**原因：** SQL 语句不符合 SQLite 语法规范，例如拼写错误、缺少关键字、使用了 SQLite 不支持的语法（如 `RIGHT JOIN`）。

**解决办法：**
- 检查 SQL 关键字拼写（`CREAT TABLE` 应为 `CREATE TABLE`）。
- SQLite 仅支持 `LEFT JOIN`，不支持 `RIGHT JOIN` 和 `FULL OUTER JOIN`。
- 使用参数占位符 `?` 代替字符串拼接，避免拼接导致的语法问题。

## 3. 字段类型不匹配

**错误信息：**
```
TypeError: type mismatch
```

**原因：** 插入或更新数据时，传入的 JS 类型与 SQLite 列类型不一致。例如 `age` 列为 `INTEGER`，但传入值为字符串。

**解决办法：**
- 使用 `insert` / `update` API 时确保参数类型正确，`INTEGER` 列传入 `number`，`TEXT` 列传入 `string`。
- 执行 `executeSql` 传参时，利用 SQLite 的类型亲和性（Type Affinity）做转换，但不建议依赖此机制。
- 建表时明确定义列类型，避免使用 `VARCHAR`（SQLite 不支持，会当作 `TEXT` 处理）。

## 4. 数据库或表不存在

**错误信息：**
```
Sqlite: no such table: xxx
```

**原因：** 访问的表尚未创建，或数据库文件路径错误。

**解决办法：**
- 确认 `getRdbStore()` 调用成功后再操作数据库。
- 确认建表 SQL 已执行成功。建议在应用启动时调用 `executeSql` 执行 `CREATE TABLE IF NOT EXISTS`。
- 检查数据库文件路径，确保不同模块使用相同的 `StoreConfig.name`。

## 5. ResultSet 未关闭导致内存泄漏

**错误信息：**
```
RuntimeError: Row set is closed
```

**原因：** `ResultSet` 对象使用后未调用 `close()`，再次访问已关闭的行集时抛出异常。

**解决办法：**
- 使用 try/finally 确保 `resultSet.close()` 总是执行：

```ts
const resultSet = await store.query(predicates, columns);
try {
  while (resultSet.goToNextRow()) {
    // 读取数据
  }
} finally {
  resultSet.close();
}
```

- 不要将 ResultSet 传出函数作用域以外使用，应在同一函数内完成读取和关闭。
