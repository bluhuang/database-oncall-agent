# relational_store 性能优化建议

## 索引的使用

未加索引时，SQLite 需要对整张表做全表扫描（SCAN TABLE），表数据量越大性能越差。合理创建索引可以大幅提升查询速度。

### 单列索引

```sql
-- 为经常作为 WHERE 条件的字段创建索引
CREATE INDEX idx_user_age ON user(age);

-- 查询时如有如下 SQL，将使用 idx_user_age 索引
SELECT * FROM user WHERE age > 25;
```

### 复合索引

```sql
-- 多条件查询适合复合索引（注意列顺序：等值条件在前，范围条件在后）
CREATE INDEX idx_user_name_age ON user(name, age);

-- 高效使用该索引的查询
SELECT * FROM user WHERE name = '张三' AND age > 25;
```

## 避免全表扫描

以下写法容易导致索引失效，应当避免：

```sql
-- 不推荐：对索引列使用函数
SELECT * FROM user WHERE substr(name, 1, 1) = '张';       -- 索引失效

-- 推荐：改用 LIKE（后缀匹配不会走索引）
SELECT * FROM user WHERE name LIKE '张%';                  -- 前缀匹配，可走索引

-- 不推荐：隐式类型转换
SELECT * FROM user WHERE age = '25';                       -- age 是 INTEGER，'25' 是字符串

-- 推荐：类型一致
SELECT * FROM user WHERE age = 25;
```

## 使用 EXPLAIN QUERY PLAN 分析查询

SQLite 提供了 `EXPLAIN QUERY PLAN` 命令，可以查看查询优化器是否使用了索引：

```sql
EXPLAIN QUERY PLAN SELECT * FROM user WHERE age > 25;
```

输出示例：

```
-- 无索引时的输出（全表扫描）：
SCAN TABLE user

-- 有索引时的输出（索引查找）：
SEARCH TABLE user USING INDEX idx_user_age (age>?)
```

看到 `SCAN TABLE` 意味着全表扫描，应评估是否需要加索引。看到 `SEARCH TABLE ... USING INDEX` 说明索引被命中，查询效率较高。

## 批量操作性能

对于大量数据的插入或更新，逐条执行 SQL 效率很低：

```ts
// 不推荐：逐条插入（每次执行都涉及磁盘 I/O 和日志写入）
for (const item of items) {
  await store.executeSql('INSERT INTO log (message) VALUES (?)', [item]);
}

// 推荐：在事务中批量执行（减少磁盘 I/O 次数）
await store.beginTransaction();
try {
  for (const item of items) {
    await store.executeSql('INSERT INTO log (message) VALUES (?)', [item]);
  }
  await store.setTransactionSuccessful();
} finally {
  await store.endTransaction();
}
```

将 1000 条插入放在一个事务中执行，耗时通常可降低 10~50 倍。

## ResultSet 使用规范

- 使用完毕后必须调用 `resultSet.close()`，否则会导致游标泄漏和内存占用。
- 避免一次性查询大量数据：如果只需前 20 条，使用 `LIMIT 20 OFFSET 0`。
- 分页查询使用 `LIMIT ? OFFSET ?` 时，配合 `ORDER BY` 确保结果顺序稳定。
