# relational_store 事务管理

## 为什么需要事务

当需要批量执行多条 SQL（例如转账：扣减余额 + 增加对方余额）时，必须保证操作的原子性——要么全部成功，要么全部回滚。`relational_store` 提供了完整的事务 API。

## 事务的基本流程

```ts
import { relationalStore } from '@kit.ArkData';

// 获取数据库实例
const store = await getStore();

try {
  // 第 1 步：开启事务
  await store.beginTransaction();

  // 第 2 步：执行多条 SQL
  await store.executeSql('UPDATE account SET balance = balance - 100 WHERE id = 1');
  await store.executeSql('UPDATE account SET balance = balance + 100 WHERE id = 2');

  // 第 3 步：标记事务成功
  await store.setTransactionSuccessful();
} catch (err) {
  console.error('事务失败，自动回滚', err);
} finally {
  // 第 4 步：结束事务（提交或回滚）
  // 如果前面调用了 setTransactionSuccessful() 则提交，否则回滚
  await store.endTransaction();
}
```

## 关键方法说明

| 方法 | 作用 |
|------|------|
| `beginTransaction()` | 开启一个新事务。同一线程中事务可以嵌套，外层提交时才真正提交。 |
| `setTransactionSuccessful()` | 标记事务成功。必须在 `endTransaction` 之前调用，否则事务会被回滚。 |
| `endTransaction()` | 结束事务。如果已标记成功则提交，否则回滚所有变更。 |

## 事务回滚场景

以下情况会自动触发回滚（无需手动调用 `rollback`）：

- 在 `endTransaction()` 之前 **没有** 调用 `setTransactionSuccessful()`
- `beginTransaction()` 和 `endTransaction()` 之间的代码抛出未捕获异常
- 数据库引擎检测到死锁或 `SQLITE_BUSY`

## 嵌套事务

SQLite 的事务使用计数器机制：外层 `beginTransaction` 将计数置为 1，内层 `beginTransaction` 计数加 1，对应的 `endTransaction` 使计数递减。只有当最外层的 `endTransaction` 执行时，事务才会真正提交或回滚。

```ts
// 外层事务
await store.beginTransaction();
try {
  await insertUser(store);

  // 内层事务（嵌套）
  await store.beginTransaction();
  try {
    await insertLog(store);
    await store.setTransactionSuccessful();
  } finally {
    await store.endTransaction();
  }

  await store.setTransactionSuccessful();
} finally {
  // 此时才真正提交
  await store.endTransaction();
}
```

## 常见错误与注意事项

1. **忘记调用 `setTransactionSuccessful()`**
   - `endTransaction()` 会默认回滚！务必在提交前调用 `setTransactionSuccessful()`。

2. **事务内执行耗时操作**
   - SQLite 是单线程写入，长事务会阻塞其他写入操作。事务应尽量短小。

3. **事务嵌套顺序**
   - 确保 `beginTransaction` 和 `endTransaction` 严格成对出现，最好使用 try/finally 保证最终执行。
