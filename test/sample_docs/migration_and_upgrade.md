# 数据库迁移与版本升级

## 为什么需要迁移

应用迭代过程中，数据库结构往往需要变更：新增字段、修改表结构、添加索引等。直接删除旧表重建会导致用户数据丢失，因此需要一套安全的迁移机制。

## 版本号管理

`relational_store` 通过 `StoreConfig.version` 管理数据库版本。每次打开数据库时，框架会对比当前版本与上次存储的版本，触发对应回调。

```ts
const STORE_CONFIG: relationalStore.StoreConfig = {
  name: 'my_app.db',
  securityLevel: relationalStore.SecurityLevel.S1,
  version: 3,  // 当前数据库版本
};
```

## 使用 onUpgrade 迁移

在 `getRdbStore()` 的第三个参数中传入回调，监听版本变更：

```ts
const store = await relationalStore.getRdbStore(
  context,
  STORE_CONFIG,
  {
    onUpgrade: async (oldVersion: number, newVersion: number) => {
      console.log(`数据库从 v${oldVersion} 升级到 v${newVersion}`);

      if (oldVersion < 2) {
        // v1 → v2：新增 email 字段
        await store.executeSql(
          'ALTER TABLE user ADD COLUMN email TEXT'
        );
      }

      if (oldVersion < 3) {
        // v2 → v3：新增索引
        await store.executeSql(
          'CREATE INDEX idx_user_email ON user(email)'
        );
      }
    },
  }
);
```

## 迁移策略

### 1. 增量迁移（推荐）

每个版本只做增量变更，使用 `if` 判断逐步执行，保证从任意旧版本都能升级到最新版。

```
旧版本 → [v1→v2] → [v2→v3] → [v3→v4] → 当前版本
```

### 2. 重建迁移

当表结构变更较大时（如拆分表、重命名列），SQLite 的 `ALTER TABLE` 能力有限，此时采用"建新表 → 迁移数据 → 删旧表 → 重命名"策略：

```ts
if (oldVersion < 4) {
  // v3 → v4：重构 user 表，拆分 name 为 first_name + last_name
  await store.executeSql('CREATE TABLE user_new (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT, age INTEGER)');
  await store.executeSql('INSERT INTO user_new (id, first_name, last_name, age) SELECT id, name, \'\', age FROM user');
  await store.executeSql('DROP TABLE user');
  await store.executeSql('ALTER TABLE user_new RENAME TO user');
}
```

## 预置 SQL 脚本管理

对于复杂迁移，建议将 SQL 脚本拆分为独立文件，按版本号命名：

```
database/
├── migrations/
│   ├── 001_create_user.sql
│   ├── 002_add_email.sql
│   └── 003_add_index_email.sql
```

在 `onUpgrade` 中根据版本号读取并执行对应脚本：

```ts
onUpgrade: async (oldVersion: number, newVersion: number) => {
  for (let v = oldVersion + 1; v <= newVersion; v++) {
    const sql = await readMigrationSql(`migrations/${String(v).padStart(3, '0')}_*.sql`);
    if (sql) {
      await store.executeSql(sql);
    }
  }
}
```

## 注意事项

- `ALTER TABLE` 只能添加列，不能删除或修改列。如需修改结构，使用重建策略。
- 新增列必须有默认值或允许为 `NULL`（已有行会自动填充默认值）。
- 迁移操作建议放在事务中执行，防止中途失败导致数据不一致。
- 上线前务必在测试设备上模拟从所有旧版本升级到最新版的流程。
