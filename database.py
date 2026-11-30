from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime

SQLALCHEMY_DATABASE_URL = "postgresql://myuser:mysecretpassword@localhost:5432/mydb"
engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class DocumentRecord(Base):
    __tablename__ = "document_records"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    file_type = Column(String)
    file_hash = Column(String, unique=True, index=True)  # 👈 新增：文件MD5指纹，唯一约束
    upload_time = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="已入库")

Base.metadata.create_all(bind=engine)